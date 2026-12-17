"""Provider-neutral chat interface + Gemini implementation (+ a scripted fake for tests).

The agent code only talks to `ChatSession` (send_user / send_tool_results). Swapping Gemini for
another provider means writing one new session class - nothing else changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol


@dataclass
class ToolCall:
    id: str | None
    name: str
    args: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class UsageStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    retries: int = 0
    cache_hits: int = 0

    def add(self, r: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += r.input_tokens
        self.output_tokens += r.output_tokens
        self.latency_s += r.latency_s

    def as_dict(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "latency_s": round(self.latency_s, 2), "retries": self.retries,
                "cache_hits": self.cache_hits}


class DailyQuotaExceeded(RuntimeError):
    """Free-tier daily request quota used up. Re-run later; cached calls replay instantly."""


class ChatSession(Protocol):
    def send_user(self, text: str) -> LLMResponse: ...
    def send_tool_results(self, results: list[tuple[ToolCall, dict]]) -> LLMResponse: ...


class LLM(Protocol):
    usage: UsageStats
    def start_chat(self, system: str, tools: list[dict]) -> ChatSession: ...
    def generate_json(self, system: str, prompt: str) -> dict: ...


# ====================================================================== Gemini
class GeminiLLM:
    """Gemini via the official `google-genai` SDK. Reads GEMINI_API_KEY (or GOOGLE_API_KEY)."""

    def __init__(self, model: str | None = None, temperature: float = 0.2,
                 min_interval_s: float | None = None, max_retries: int = 6, cache_dir: str | None = None):
        from google import genai  # imported lazily so tests run without the SDK/key

        self.genai = genai
        self.client = genai.Client()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
        self.temperature = temperature
        self.min_interval_s = float(os.getenv("GEMINI_MIN_INTERVAL_S", min_interval_s if min_interval_s is not None else 4.0))
        self.max_retries = max_retries
        self.usage = UsageStats()
        self._last_call = 0.0
        # Every response is saved here; identical requests are replayed from disk, so an interrupted
        # benchmark resumes where it stopped without paying for the same calls twice.
        cache = os.getenv("GEMINI_CACHE_DIR", "results/llm_cache") if cache_dir is None else cache_dir
        self.cache_dir = Path(cache) if cache else None

    # ------------------------------------------------------------------ record / replay cache
    def _cache_key(self, contents, config) -> str:
        blob = json.dumps({
            "model": self.model,
            "config": config.model_dump(mode="json", exclude_none=True),
            "contents": [c.model_dump(mode="json", exclude_none=True) for c in contents],
        }, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def _cache_get(self, key: str):
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        from google.genai import types

        data = json.loads(path.read_text(encoding="utf-8"))
        return types.GenerateContentResponse.model_validate(data["response"]), data["latency_s"]

    def _cache_put(self, key: str, resp, latency: float) -> None:
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(
                {"model": self.model, "latency_s": round(latency, 3),
                 "response": resp.model_dump(mode="json", exclude_none=True)}), encoding="utf-8")

    def _generate(self, contents, config) -> tuple[object, float]:
        from google.genai import errors

        key = self._cache_key(contents, config)
        hit = self._cache_get(key)
        if hit is not None:
            self.usage.cache_hits += 1
            return hit

        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            self._last_call = t0
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                latency = time.time() - t0
                self._cache_put(key, resp, latency)
                return resp, latency
            except (errors.ClientError, errors.ServerError) as e:
                code = getattr(e, "code", None)
                msg = str(e)
                if code == 429 and "PerDay" in msg:
                    raise DailyQuotaExceeded(msg[:300]) from e  # retrying today is pointless
                if (code == 429 or (code and code >= 500)) and attempt < self.max_retries:
                    self.usage.retries += 1
                    m = re.search(r"retry in ([\d.]+)s", msg)
                    time.sleep(min(120, float(m.group(1)) + 1 if m else 10 * 2 ** attempt))
                    continue
                raise
        raise RuntimeError("unreachable")

    def start_chat(self, system: str, tools: list[dict]) -> "GeminiChat":
        return GeminiChat(self, system, tools)

    def generate_json(self, system: str, prompt: str) -> dict:
        from google.genai import types

        config = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                             response_mime_type="application/json")
        resp, lat = self._generate([types.Content(role="user", parts=[types.Part.from_text(text=prompt)])], config)
        r = _to_response(resp, lat)
        self.usage.add(r)
        try:
            return json.loads(r.text)
        except json.JSONDecodeError:
            return {}


def _to_response(resp, latency: float) -> LLMResponse:
    calls = [ToolCall(getattr(fc, "id", None), fc.name, dict(fc.args or {})) for fc in (resp.function_calls or [])]
    parts = (resp.candidates[0].content.parts or []) if resp.candidates and resp.candidates[0].content else []
    text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
    um = resp.usage_metadata
    return LLMResponse(text=text, tool_calls=calls,
                       input_tokens=(um.prompt_token_count or 0) if um else 0,
                       output_tokens=((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0,
                       latency_s=latency)


class GeminiChat:
    def __init__(self, llm: GeminiLLM, system: str, tools: list[dict]):
        from google.genai import types

        self.llm, self.types = llm, types
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["parameters"])
                 if t["parameters"].get("properties") else
                 types.FunctionDeclaration(name=t["name"], description=t["description"])
                 for t in tools]
        self.config = types.GenerateContentConfig(
            system_instruction=system, temperature=llm.temperature,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        self.contents: list = []

    def _call(self) -> LLMResponse:
        resp, lat = self.llm._generate(self.contents, self.config)
        if resp.candidates and resp.candidates[0].content:
            self.contents.append(resp.candidates[0].content)  # keep model turn verbatim (incl. thought signatures)
        r = _to_response(resp, lat)
        self.llm.usage.add(r)
        return r

    def send_user(self, text: str) -> LLMResponse:
        self.contents.append(self.types.Content(role="user", parts=[self.types.Part.from_text(text=text)]))
        return self._call()

    def send_tool_results(self, results: list[tuple[ToolCall, dict]]) -> LLMResponse:
        parts = [self.types.Part.from_function_response(name=c.name, response={"result": r}, id=c.id)
                 for c, r in results]
        self.contents.append(self.types.Content(role="user", parts=parts))
        return self._call()


# ====================================================================== fake (tests / offline demo)
class ScriptedLLM:
    """Deterministic stand-in used ONLY in tests.

    `policy(chat) -> LLMResponse` sees the chat's system prompt and history, so one policy can play
    several agents. `json_fn(system, prompt) -> dict` answers `generate_json` (the supervisor).
    """

    def __init__(self, policy: Callable[["ScriptedChat"], LLMResponse] | None = None,
                 json_fn: Callable[[str, str], dict] | None = None):
        self.policy = policy or (lambda chat: LLMResponse(text="ok", tool_calls=[]))
        self.json_fn = json_fn or (lambda system, prompt: {})
        self.usage = UsageStats()

    def start_chat(self, system: str, tools: list[dict]) -> "ScriptedChat":
        return ScriptedChat(self, system, tools)

    def generate_json(self, system: str, prompt: str) -> dict:
        self.usage.calls += 1
        return self.json_fn(system, prompt)


class ScriptedChat:
    def __init__(self, llm: ScriptedLLM, system: str, tools: list[dict]):
        self.llm, self.system, self.tools, self.history = llm, system, tools, []

    def _step(self) -> LLMResponse:
        r = self.llm.policy(self)
        self.llm.usage.add(r)
        self.history.append(("model", r))
        return r

    def send_user(self, text: str) -> LLMResponse:
        self.history.append(("user", text))
        return self._step()

    def send_tool_results(self, results):
        self.history.append(("tools", results))
        return self._step()

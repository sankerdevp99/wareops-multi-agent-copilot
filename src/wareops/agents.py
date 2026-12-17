"""Specialist agents (order / inventory / fleet / report), the supervisor, and the single-agent baseline.

A specialist is a tool-calling loop over ONLY its own tools. The supervisor never calls warehouse tools:
it routes the request to specialists one at a time, reads their results, and writes the final answer.
"""
from __future__ import annotations

import json

from .llm import LLM, ToolCall
from .tools import Tool, run_tool, tools_for
from .world import Warehouse

AGENTS = ("order", "inventory", "fleet", "report")

COMMON_RULES = """Warehouse facts: shift minute 0 = 06:00, so times are 'HH:MM'. Zones A-D; A is nearest the dock,
D farthest. Robots (AMRs) pick only in their assigned zone. Stock is allocated to EXPRESS orders first, then by
earliest cut-off; an order that cannot get all its lines is BLOCKED_BY_STOCK and is not picked.

Rules:
- Use your tools for every fact. Never guess IDs or numbers; if a tool returns an error, fix the call.
- Call several tools in the same turn when they are independent.
- Tools whose description starts with PROPOSE only queue an action for HUMAN APPROVAL. Use them ONLY when the
  task explicitly asks you to change, fix, raise, move, hold, expedite or otherwise act. For questions, never
  propose actions (you may suggest them in words).
- After a proposal, say it is awaiting approval; never claim it is done.
- Finish with a short factual result: the key numbers and IDs, no filler."""

SPECIALIST_ROLES = {
    "order": "You are the ORDER agent of a warehouse copilot. You own customer orders: status, lines, "
             "priority, cut-off times, holds, and whether stock is allocated to them.",
    "inventory": "You are the INVENTORY agent of a warehouse copilot. You own SKU stock: on hand, reserved, "
                 "available, shortfalls vs pending orders, low stock, replenishment requests and slotting zones.",
    "fleet": "You are the FLEET agent of a warehouse copilot. You own the AMR robot fleet: status, battery, zone "
             "assignment, the shift forecast (predicted late orders, ETAs, utilization) and WHAT-IF simulation. "
             "For any 'what if' question, run simulate_what_if and report scenario vs baseline.",
    "report": "You are the REPORT agent of a warehouse copilot. You write shift summaries from the KPI tool and "
              "report what actions were executed or rejected this shift.",
}

SUPERVISOR_PROMPT = """You are the SUPERVISOR of a multi-agent warehouse operations copilot. You never see warehouse data
directly: you route work to specialist agents, read their results, then write the final answer.

Specialists:
- order: customer orders: status, lines, priority, cut-off times, holds, stock allocation per order, orders blocked
  by stock. Actions it can propose: expedite / hold / release an order.
- inventory: SKU stock: on hand, available, reserved, shortfall, low stock, finding a SKU by product name, which
  zone a SKU is slotted in. Actions: replenishment request, relocate a SKU to another zone.
- fleet: AMR robots: status, battery, zone assignment; shift forecast: predicted late orders, order ETAs, zone
  utilization; WHAT-IF simulation (robots offline/added/reassigned, SKUs re-slotted, more demand). Actions:
  reassign a robot, send a robot to charge.
- report: overall shift KPI summary; log of executed / rejected actions.

How to work:
1. Call the fewest specialists needed, one at a time. Give each a precise, self-contained task with every ID and
   number it needs from earlier results (specialists do not see the conversation).
2. Cross-domain requests need several specialists in sequence, e.g. "why is SO-x late?" -> order (lines, stock)
   then fleet (ETA) if needed; "is <product> going to cause problems?" -> inventory then order.
3. Only ask a specialist to PROPOSE an action when the user asked for something to be done or changed. Actions
   are queued for human approval; they are never executed without it.
4. Use the conversation history to resolve references like "it", "that order", "the same robot".
5. When you have what you need, FINISH with the answer: direct, specific, with the key numbers and IDs from the
   specialists' results. Never invent facts. If actions were proposed, list them and say they await approval.

Reply with JSON only: {"next": "order" | "inventory" | "fleet" | "report" | "FINISH",
                        "task": "<task for the specialist, or empty>",
                        "answer": "<final answer when next is FINISH, else empty>"}"""

SINGLE_AGENT_PROMPT = ("You are a warehouse operations copilot with direct access to all warehouse tools "
                       "(orders, inventory, robot fleet and simulation, reports).\n\n" + COMMON_RULES +
                       "\n- Use the conversation history to resolve references like 'it' or 'that order'."
                       "\n- Finish with the final answer for the user: direct, with key numbers and IDs.")


def _compact(obj, limit: int = 7000) -> dict:
    """Keep tool results inside a sane context budget."""
    text = json.dumps(obj, default=str)
    if len(text) <= limit:
        return obj
    return {"truncated": True, "partial_json": text[:limit]}


def run_tool_loop(llm: LLM, world: Warehouse, system: str, tools: list[Tool], task: str, agent: str,
                  max_steps: int = 6) -> dict:
    """Generic tool-calling loop. Returns the final text, proposed actions and a trace of tool calls."""
    allowed = {t.name for t in tools}
    chat = llm.start_chat(system, [t.schema() for t in tools])
    resp = chat.send_user(task)
    calls, proposed = [], []
    steps = 1
    while resp.tool_calls and steps < max_steps:
        results: list[tuple[ToolCall, dict]] = []
        for tc in resp.tool_calls:
            if tc.name not in allowed:
                out = {"ok": False, "error": f"Tool '{tc.name}' is not available to the {agent} agent."}
            else:
                out = run_tool(world, tc.name, tc.args)
            if out.get("ok") and "proposed" in out:
                prop = {**out["proposed"], "agent": agent if agent != "single" else out["proposed"]["agent"]}
                proposed.append(prop)
                out = {"ok": True, "status": "QUEUED_FOR_HUMAN_APPROVAL", "action_id": prop["action_id"],
                       "summary": prop["summary"], "note": "Not executed yet. A human must approve it."}
            calls.append({"tool": tc.name, "args": tc.args, "ok": bool(out.get("ok")),
                          "error": out.get("error")})
            results.append((tc, _compact(out)))
        resp = chat.send_tool_results(results)
        steps += 1
    text = resp.text.strip()
    if resp.tool_calls:  # step budget exhausted while still calling tools
        text = (text + "\n" if text else "") + "[stopped: tool-call budget reached]"
    return {"result": text or "(no answer)", "tool_calls": calls, "proposed": proposed, "steps": steps}


def run_specialist(llm: LLM, world: Warehouse, agent: str, task: str, max_steps: int = 6) -> dict:
    system = SPECIALIST_ROLES[agent] + "\n\n" + COMMON_RULES
    return run_tool_loop(llm, world, system, tools_for(agent), task, agent, max_steps)


def render_history(messages: list[dict], last: int = 8) -> str:
    if not messages:
        return "(none)"
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[-last:])


def supervisor_prompt(history: list[dict], request: str, hops: list[dict], pending: list[dict],
                      hops_left: int) -> str:
    parts = [f"Conversation so far:\n{render_history(history)}", f"Current user request:\n{request}"]
    if hops:
        parts.append("Specialist results so far (this request):\n" + "\n\n".join(
            f"[{i + 1}] {h['agent']} <- task: {h['task']}\nresult: {h['result']}" for i, h in enumerate(hops)))
    else:
        parts.append("Specialist results so far (this request): (none)")
    if pending:
        parts.append("Actions proposed and awaiting human approval:\n" +
                     "\n".join(f"- {p['action_id']}: {p['summary']}" for p in pending))
    if hops_left <= 0:
        parts.append("Specialist budget used up: you MUST reply with next = FINISH now.")
    else:
        parts.append(f"Specialist calls left for this request: {hops_left}.")
    return "\n\n".join(parts)


def supervise(llm: LLM, history: list[dict], request: str, hops: list[dict], pending: list[dict],
              hops_left: int) -> dict:
    prompt = supervisor_prompt(history, request, hops, pending, hops_left)
    decision = {}
    for _ in range(2):  # one retry on malformed JSON
        decision = llm.generate_json(SUPERVISOR_PROMPT, prompt) or {}
        if str(decision.get("next", "")).strip().lower() in AGENTS + ("finish",):
            break
    nxt = str(decision.get("next", "FINISH")).strip().lower()
    if nxt not in AGENTS or hops_left <= 0:
        nxt = "FINISH"
    answer = str(decision.get("answer") or "").strip()
    if nxt == "FINISH" and not answer:
        answer = hops[-1]["result"] if hops else "Sorry, I could not work that out."
    return {"next": nxt, "task": str(decision.get("task") or request).strip(), "answer": answer}

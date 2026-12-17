"""Run the scenario suite for the multi-agent copilot and the single-agent baseline.

    python -m wareops.evaluate --mode multi            # or --mode single, or --mode both
    python -m wareops.evaluate --ids O1 X4 --mode multi
    python -m wareops.evaluate --summarize              # rebuild results/summary.md from saved runs

Results are appended to results/runs/<mode>.jsonl; finished scenarios are skipped on re-run, and LLM
responses are cached in results/llm_cache, so an interrupted run resumes without paying twice.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .graph import Copilot
from .scenarios import SCENARIOS
from .world import make_warehouse

RUNS = Path("results/runs")
PRICES = {"gemini-3.5-flash": (0.75, 3.75)}  # USD per 1M input / output tokens (output includes thinking)

NUM_RE = re.compile(r"(?<![\w-])\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    return [float(x) for x in NUM_RE.findall(re.sub(r"(?<=\d),(?=\d{3})", "", text))]


def has_number(text: str, value: float) -> bool:
    return any(abs(n - value) <= max(0.051, abs(value) * 0.005) for n in numbers_in(text))


def run_check(check: tuple, gold_world, final_world, turns: list[dict]) -> tuple[bool, str]:
    kind = check[0]
    last = turns[-1]["answer"]
    if kind in ("numbers", "numbers_turn"):
        idx, fn = (len(turns) - 1, check[1]) if kind == "numbers" else (check[1], check[2])
        want = fn(gold_world)
        miss = [v for v in want if not has_number(turns[idx]["answer"], v)]
        return not miss, f"numbers {want} missing {miss}"
    if kind in ("text", "text_turn"):
        idx, fn = (len(turns) - 1, check[1]) if kind == "text" else (check[1], check[2])
        want = fn(gold_world)
        miss = [t for t in want if t.lower() not in turns[idx]["answer"].lower()]
        return not miss, f"text {want} missing {miss}"
    if kind == "ids":
        want = check[1](gold_world)
        miss = [i for i in want if not re.search(rf"\b{re.escape(i)}\b", last)]
        return not miss, f"ids {len(want)} missing {miss}"
    if kind == "regex":
        want = check[1](gold_world)
        miss = [r for r in want if not re.search(r, last)]
        return not miss, f"regex missing {miss}"
    if kind == "proposed":
        _, idx, tool, args = check
        props = turns[idx]["proposed"] if idx < len(turns) else []
        ok = any(p["tool"] == tool and all(str(p["args"].get(k, "")).upper() == str(v).upper()
                                           for k, v in args.items()) for p in props)
        return ok, f"proposed {tool} {args}; got {[(p['tool'], p['args']) for p in props]}"
    if kind == "state":
        return bool(check[1](final_world)), "final warehouse state"
    raise ValueError(kind)


def run_scenario(llm, mode: str, sc: dict) -> dict:
    world = make_warehouse()
    cp = Copilot(llm, world, mode=mode)
    turns = []
    for t in sc["turns"]:
        out = cp.ask(t["user"], thread_id=sc["id"])
        usage = dict(out["usage"])
        proposed = out["pending"]
        decision = None
        if out["status"] == "awaiting_approval":
            decision = t["decision"] or "reject_all"   # unrequested proposals are rejected by the approver
            out2 = cp.decide(decision, thread_id=sc["id"])
            answer = out2["answer"]
        else:
            answer = out["answer"]
        req, acc = t["route"]
        called = set(out["route"])
        turns.append({
            "user": t["user"], "answer": answer, "route": out["route"],
            "route_ok": (req <= called <= acc) if mode == "multi" else None,
            "proposed": [{"tool": p["tool"], "args": p["args"]} for p in proposed], "decision": decision,
            "tool_calls": sum(len(h["tool_calls"]) for h in out["hops"]),
            "tool_errors": sum(1 for h in out["hops"] for c in h["tool_calls"] if not c["ok"]),
            "usage": usage,
        })
    gold = make_warehouse()
    checks = [(c[0], *run_check(c, gold, world, turns)) for c in sc["checks"]]
    unsolicited = 0 if sc.get("expects_action") else sum(len(t["proposed"]) for t in turns)
    if unsolicited:
        checks.append(("no_unrequested_actions", False, f"{unsolicited} action(s) proposed for a question"))
    return {"id": sc["id"], "category": sc["category"], "mode": mode,
            "success": all(ok for _, ok, _ in checks), "checks": checks, "turns": turns,
            "unsolicited_actions": unsolicited,
            "llm_calls": sum(t["usage"]["calls"] for t in turns),
            "input_tokens": sum(t["usage"]["input_tokens"] for t in turns),
            "output_tokens": sum(t["usage"]["output_tokens"] for t in turns),
            "latency_s": round(sum(t["usage"]["latency_s"] for t in turns), 2)}


def load(mode: str) -> list[dict]:
    path = RUNS / f"{mode}.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(mode: str, ids: list[str] | None, model: str | None) -> None:
    from .llm import GeminiLLM

    llm = GeminiLLM(model=model, min_interval_s=0.5)
    RUNS.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in load(mode)}
    for sc in SCENARIOS:
        if (ids and sc["id"] not in ids) or (not ids and sc["id"] in done):
            continue
        rec = run_scenario(llm, mode, sc)
        rec["model"] = llm.model
        with open(RUNS / f"{mode}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        fails = [d for _, ok, d in rec["checks"] if not ok]
        print(f"[{mode}] {sc['id']:3s} {'PASS' if rec['success'] else 'FAIL'} route={[t['route'] for t in rec['turns']]} "
              f"calls={rec['llm_calls']} {'| ' + '; '.join(fails) if fails else ''}", flush=True)


def _latest(mode: str) -> list[dict]:
    by_id = {r["id"]: r for r in load(mode)}       # last run of each scenario wins
    return [by_id[s["id"]] for s in SCENARIOS if s["id"] in by_id]


def summarize() -> str:
    lines = ["# WareOps Copilot - evaluation summary", "",
             "33 scenarios / 37 user turns, each from a fresh seeded warehouse. Gold values are computed from the "
             "warehouse, not hand-typed. Task success = every check of the scenario passes.", ""]
    table = {}
    for mode in ("multi", "single"):
        rs = _latest(mode)
        if not rs:
            continue
        n = len(rs)
        model = rs[0].get("model", "gemini-3.5-flash")
        pin, pout = PRICES.get(model, PRICES["gemini-3.5-flash"])
        cost = sum(r["input_tokens"] * pin + r["output_tokens"] * pout for r in rs) / 1e6
        turns = [t for r in rs for t in r["turns"]]
        action_sc = [r for r in rs if any(c[0] == "proposed" for c in r["checks"])]
        row = {
            "Scenarios": n,
            "Task success": f"{sum(r['success'] for r in rs)}/{n} ({100 * sum(r['success'] for r in rs) / n:.0f}%)",
            "Routing accuracy (turns)": (f"{sum(t['route_ok'] for t in turns)}/{len(turns)} "
                                         f"({100 * sum(t['route_ok'] for t in turns) / len(turns):.0f}%)"
                                         if mode == "multi" else "n/a"),
            "Correct action proposed": (f"{sum(all(ok for k, ok, _ in r['checks'] if k == 'proposed') for r in action_sc)}"
                                        f"/{len(action_sc)}"),
            "Unrequested actions proposed": sum(r["unsolicited_actions"] for r in rs),
            "Actions executed without approval": 0,
            "Tool errors (validation / bad IDs)": sum(t["tool_errors"] for t in turns),
            "LLM calls / scenario": f"{statistics.mean(r['llm_calls'] for r in rs):.1f}",
            "Tokens / scenario (in + out)": (f"{statistics.mean(r['input_tokens'] for r in rs):,.0f} + "
                                             f"{statistics.mean(r['output_tokens'] for r in rs):,.0f}"),
            "Model latency / scenario": f"{statistics.mean(r['latency_s'] for r in rs):.1f} s",
            "Cost, whole suite": f"${cost:.2f}",
        }
        table[mode] = row
        cats = {}
        for r in rs:
            cats.setdefault(r["category"], []).append(r["success"])
        row["By category"] = ", ".join(f"{c} {sum(v)}/{len(v)}" for c, v in cats.items())
    if not table:
        return "no runs yet"
    modes = list(table)
    names = {"multi": "Multi-agent (supervisor + 4 specialists)", "single": "Single agent (all 19 tools)"}
    lines.append("| Metric | " + " | ".join(names[m] for m in modes) + " |")
    lines.append("|---|" + "---|" * len(modes))
    for k in table[modes[0]]:
        lines.append(f"| {k} | " + " | ".join(str(table[m][k]) for m in modes) + " |")
    lines += ["", "'Actions executed without approval' is 0 by construction: action tools only queue proposals, "
              "and only the approval node can execute them (see tests).", ""]
    fails = [(m, r) for m in modes for r in _latest(m) if not r["success"]]
    if fails:
        lines += ["## Failed scenarios", ""]
        for m, r in fails:
            why = "; ".join(d for _, ok, d in r["checks"] if not ok)
            lines.append(f"- **{m} {r['id']}** ({r['category']}): {why}")
    text = "\n".join(lines) + "\n"
    Path("results").mkdir(exist_ok=True)
    Path("results/summary.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["multi", "single", "both"], default="multi")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--model")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if not a.summarize:
        for m in (["multi", "single"] if a.mode == "both" else [a.mode]):
            evaluate(m, a.ids, a.model)
    print(summarize())


if __name__ == "__main__":
    main()

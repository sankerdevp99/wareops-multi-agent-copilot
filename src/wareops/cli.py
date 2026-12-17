"""Command-line chat with the copilot.

    python -m wareops.cli                          # interactive chat (asks you to approve actions)
    python -m wareops.cli -q "Which orders are late?" -q "Move AMR-03 to zone D" --approve
    python -m wareops.cli --mode single            # the single-agent baseline

Memory is saved in results/memory.sqlite (SQLite checkpointer) per --thread, so a conversation can be
continued in a later run. The warehouse is rebuilt from its seed on every start.
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from .graph import Copilot
from .llm import GeminiLLM
from .world import make_warehouse


def show(out: dict, verbose: bool) -> None:
    if verbose:
        for i, h in enumerate(out["hops"], 1):
            print(f"  [{i}] -> {h['agent']}: {h['task'][:160]}")
            for c in h["tool_calls"]:
                print(f"        {c['tool']}({c['args']}){'' if c['ok'] else '  ERROR: ' + str(c['error'])}")
    print(f"\nCopilot [{' -> '.join(out['route']) or 'no specialist'}]:\n{out['answer']}")
    u = out["usage"]
    print(f"  ({u['calls']} LLM calls, {u['input_tokens']:.0f} in / {u['output_tokens']:.0f} out tokens)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", action="append", help="non-interactive: ask these in order")
    ap.add_argument("--approve", action="store_true", help="non-interactive: approve proposed actions")
    ap.add_argument("--mode", choices=["multi", "single"], default="multi")
    ap.add_argument("--thread", default="cli")
    ap.add_argument("--memory", default="results/memory.sqlite")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    Path(a.memory).parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(a.memory, check_same_thread=False))
    cp = Copilot(GeminiLLM(min_interval_s=0.5), make_warehouse(), mode=a.mode, checkpointer=saver)

    questions = iter(a.question) if a.question else None
    while True:
        try:
            q = next(questions) if questions else input("\nYou: ").strip()
        except (StopIteration, EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        print(f"\nYou: {q}" if questions else "", end="")
        out = cp.ask(q, thread_id=a.thread)
        show(out, a.verbose)
        while out["status"] == "awaiting_approval":
            print("\nApproval needed:")
            for p in out["pending"]:
                print(f"  {p['action_id']}: {p['summary']}")
            if questions:
                choice = "y" if a.approve else "n"
            else:
                choice = input("Approve all? [y/N] ").strip().lower()
            out = cp.decide("approve_all" if choice == "y" else "reject_all", thread_id=a.thread)
            print(out["approval_note"])


if __name__ == "__main__":
    main()

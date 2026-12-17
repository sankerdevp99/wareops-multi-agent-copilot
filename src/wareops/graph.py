"""LangGraph wiring: supervisor routing, specialists, human approval (interrupt) and checkpointed memory.

    START -> supervisor --(order|inventory|fleet|report)--> specialist --> supervisor ...
                       --(FINISH, actions proposed)-------> approval [interrupt] --> finalize --> END
                       --(FINISH, nothing proposed)-------> finalize --> END

The conversation lives in the graph state and is saved by a checkpointer after every step, per thread_id.
That gives multi-turn memory ("raise a request for *it*") and lets a turn pause at the approval node and
resume later, even after a restart when the SQLite checkpointer is used.

The warehouse itself is an external system (like a real WMS database), not graph state. It only changes in
the approval node, and only for actions a human approved.
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agents import AGENTS, SINGLE_AGENT_PROMPT, render_history, run_specialist, run_tool_loop, supervise
from .llm import LLM
from .tools import execute_action, reject_action, tools_for
from .world import Warehouse


class TurnState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]   # whole conversation, kept across turns
    request: str
    hops: list[dict]                                 # specialist calls in this turn
    next: str
    task: str
    answer: str
    pending: list[dict]                              # proposed actions awaiting approval
    outcomes: list[dict]                             # executed / rejected actions this turn
    approval_note: str                               # text describing those outcomes


def _decide(decision, pending: list[dict]) -> dict[str, bool]:
    """Normalise a human decision: 'approve_all' | 'reject_all' | {action_id: 'approve'|'reject'|bool}."""
    if isinstance(decision, str):
        ok = decision.strip().lower() in ("approve_all", "approve", "yes", "y")
        return {p["action_id"]: ok for p in pending}
    decision = decision or {}
    return {p["action_id"]: decision.get(p["action_id"]) in (True, "approve", "approved", "yes")
            for p in pending}


def _approval_node(world: Warehouse):
    def approval(state: TurnState) -> dict:
        pending = state.get("pending") or []
        # Pauses the graph. The value passed to Command(resume=...) comes back here. No side effects happen
        # before this line, so re-running the node on resume is safe.
        decision = interrupt({"type": "approval_required", "actions": pending})
        verdicts = _decide(decision, pending)
        outcomes = [execute_action(world, p) if verdicts[p["action_id"]] else reject_action(world, p)
                    for p in pending]
        return {"outcomes": outcomes, "pending": []}
    return approval


def _finalize(state: TurnState) -> dict:
    answer = state.get("answer") or ""
    outcomes = state.get("outcomes") or []
    if not outcomes:
        return {"answer": answer, "approval_note": "", "messages": [{"role": "assistant", "content": answer}]}
    note = "Approval results:\n" + "\n".join(f"- {o['action_id']} {o['outcome']}: {o['summary']}" for o in outcomes)
    # The proposal text said "awaiting approval"; the stored turn records what actually happened.
    return {"answer": answer + "\n\n" + note, "approval_note": note,
            "messages": [{"role": "assistant", "content": answer + "\n\n" + note}]}


def _after_finish(state: TurnState) -> str:
    return "approval" if state.get("pending") else "finalize"


def build_multi_agent(llm: LLM, world: Warehouse, checkpointer=None, max_hops: int = 4, worker_steps: int = 6):
    def supervisor(state: TurnState) -> dict:
        hops = state.get("hops") or []
        history = (state.get("messages") or [])[:-1]          # the last message is the current request
        d = supervise(llm, history, state["request"], hops, state.get("pending") or [], max_hops - len(hops))
        return {"next": d["next"], "task": d["task"], "answer": d["answer"]}

    def make_worker(agent: str):
        def worker(state: TurnState) -> dict:
            out = run_specialist(llm, world, agent, state["task"], max_steps=worker_steps)
            hop = {"agent": agent, "task": state["task"], **out}
            return {"hops": (state.get("hops") or []) + [hop],
                    "pending": (state.get("pending") or []) + out["proposed"]}
        return worker

    g = StateGraph(TurnState)
    g.add_node("supervisor", supervisor)
    for a in AGENTS:
        g.add_node(a, make_worker(a))
        g.add_edge(a, "supervisor")
    g.add_node("approval", _approval_node(world))
    g.add_node("finalize", _finalize)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"] if s["next"] in AGENTS else _after_finish(s),
                            list(AGENTS) + ["approval", "finalize"])
    g.add_edge("approval", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def build_single_agent(llm: LLM, world: Warehouse, checkpointer=None, max_steps: int = 10):
    """Baseline: ONE agent with all 19 tools. Same approval gate and memory, no supervisor/specialists."""
    def agent(state: TurnState) -> dict:
        history = (state.get("messages") or [])[:-1]
        task = f"Conversation so far:\n{render_history(history)}\n\nCurrent user request:\n{state['request']}"
        out = run_tool_loop(llm, world, SINGLE_AGENT_PROMPT, tools_for(None), task, "single", max_steps)
        hop = {"agent": "single", "task": state["request"], **out}
        return {"hops": [hop], "pending": out["proposed"], "answer": out["result"]}

    g = StateGraph(TurnState)
    g.add_node("agent", agent)
    g.add_node("approval", _approval_node(world))
    g.add_node("finalize", _finalize)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", _after_finish, ["approval", "finalize"])
    g.add_edge("approval", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class Copilot:
    """Small facade used by the CLI, the Streamlit app and the evaluator."""

    def __init__(self, llm: LLM, world: Warehouse, mode: str = "multi", checkpointer=None, **kw):
        self.llm, self.world, self.mode = llm, world, mode
        build = build_multi_agent if mode == "multi" else build_single_agent
        self.graph = build(llm, world, checkpointer=checkpointer, **kw)

    def _cfg(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _run(self, payload, thread_id: str) -> dict:
        u0 = self.llm.usage.as_dict()
        t0 = time.time()
        self.graph.invoke(payload, self._cfg(thread_id))
        snap = self.graph.get_state(self._cfg(thread_id))
        u1 = self.llm.usage.as_dict()
        values = snap.values
        waiting = [i.value for t in snap.tasks for i in (t.interrupts or ())]
        return {
            "status": "awaiting_approval" if waiting else "done",
            "answer": values.get("answer", ""),
            "approval_note": values.get("approval_note", ""),
            "pending": waiting[0]["actions"] if waiting else [],
            "outcomes": values.get("outcomes") or [],
            "route": [h["agent"] for h in values.get("hops") or []],
            "hops": values.get("hops") or [],
            "usage": {k: round(u1[k] - u0[k], 2) for k in ("calls", "input_tokens", "output_tokens", "latency_s")},
            "wall_s": round(time.time() - t0, 2),
        }

    def awaiting(self, thread_id: str = "default") -> list[dict]:
        snap = self.graph.get_state(self._cfg(thread_id))
        waiting = [i.value for t in snap.tasks for i in (t.interrupts or ())]
        return waiting[0]["actions"] if waiting else []

    def ask(self, text: str, thread_id: str = "default") -> dict:
        if self.awaiting(thread_id):
            # The user moved on without deciding: reject (and log) the open proposals rather than drop them.
            self.decide("reject_all", thread_id)
        return self._run({"messages": [{"role": "user", "content": text}], "request": text, "hops": [],
                          "pending": [], "outcomes": [], "answer": "", "approval_note": "", "next": "",
                          "task": ""}, thread_id)

    def decide(self, decision, thread_id: str = "default") -> dict:
        """Resume a turn paused for approval: 'approve_all', 'reject_all' or {action_id: 'approve'|'reject'}."""
        return self._run(Command(resume=decision), thread_id)

    def history(self, thread_id: str = "default") -> list[dict]:
        return self.graph.get_state(self._cfg(thread_id)).values.get("messages", [])

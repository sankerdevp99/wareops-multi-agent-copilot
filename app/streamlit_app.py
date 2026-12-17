"""Streamlit UI: chat with the copilot, approve or reject its proposed actions, watch the warehouse change.

    streamlit run app/streamlit_app.py

Needs GEMINI_API_KEY in the environment.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from wareops.graph import Copilot  # noqa: E402
from wareops.tools import run_tool  # noqa: E402
from wareops.world import make_warehouse  # noqa: E402

st.set_page_config(page_title="WareOps Copilot", layout="wide")

EXAMPLES = [
    "Why are orders going to be late this shift, and what is the single best fix?",
    "Which orders are blocked by stock right now?",
    "What if AMR-12 breaks down too?",
    "Raise a replenishment request for 200 units of pop rivets.",
    "Give me a shift summary.",
]


def new_session(mode: str) -> None:
    from wareops.llm import GeminiLLM

    st.session_state.world = make_warehouse()
    st.session_state.copilot = Copilot(GeminiLLM(min_interval_s=0.5), st.session_state.world, mode=mode)
    st.session_state.chat = []          # [(role, text, meta)]
    st.session_state.pending = []
    st.session_state.mode = mode


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("WareOps Copilot")
    mode = st.radio("Architecture", ["multi", "single"], format_func=lambda m: {
        "multi": "Multi-agent (supervisor + 4 specialists)", "single": "Single agent (baseline)"}[m])
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        st.error("Set GEMINI_API_KEY and restart.")
        st.stop()
    if "copilot" not in st.session_state or st.session_state.mode != mode:
        new_session(mode)
    if st.button("Reset warehouse and chat"):
        new_session(mode)
        st.rerun()

    w = st.session_state.world
    k = run_tool(w, "get_shift_kpis", {})
    st.subheader("Shift now")
    c1, c2 = st.columns(2)
    c1.metric("Open orders", k["open_orders"])
    c2.metric("Predicted late", k["predicted_late"])
    c1.metric("Blocked by stock", k["blocked_by_stock"])
    c2.metric("Low-stock SKUs", k["low_stock_skus"])
    st.caption(f"All picking done by {k['all_picked_by']} · actions executed: {k['actions_executed_this_shift']}")
    st.subheader("Fleet")
    st.markdown("| Robot | Zone | Status | Battery |\n|---|---|---|---|\n" + "\n".join(
        f"| {r.robot_id} | {r.zone} | {r.status} | {r.battery}% |" for r in w.robots.values()))
    usage = st.session_state.copilot.llm.usage.as_dict()
    st.caption(f"LLM calls this session: {usage['calls']} · tokens {usage['input_tokens']:,} in / "
               f"{usage['output_tokens']:,} out")

# ---------------------------------------------------------------- chat
st.title("Warehouse operations copilot")
st.caption("Ask about orders, stock, robots or what-if scenarios. Nothing changes in the warehouse until you approve it.")

for role, text, meta in st.session_state.chat:
    with st.chat_message(role):
        if meta and meta.get("route"):
            st.caption("Route: supervisor → " + " → ".join(meta["route"]))
        st.markdown(text)
        if meta and meta.get("hops"):
            with st.expander("Agent trace"):
                for i, h in enumerate(meta["hops"], 1):
                    st.markdown(f"**{i}. {h['agent']}** — {h['task']}")
                    for c in h["tool_calls"]:
                        st.code(f"{c['tool']}({c['args']})" + ("" if c["ok"] else f"  -> ERROR {c['error']}"))


def handle(out: dict) -> None:
    st.session_state.chat.append(("assistant", out["answer"], {"route": out["route"], "hops": out["hops"]}))
    st.session_state.pending = out["pending"] if out["status"] == "awaiting_approval" else []


if st.session_state.pending:
    with st.container(border=True):
        st.subheader("Approval needed")
        choices = {p["action_id"]: st.checkbox(f"{p['action_id']} · {p['summary']}", value=True, key=p["action_id"])
                   for p in st.session_state.pending}
        b1, b2 = st.columns(2)
        if b1.button("Approve selected", type="primary"):
            out = st.session_state.copilot.decide({a: ("approve" if v else "reject") for a, v in choices.items()})
            st.session_state.chat.append(("assistant", out["approval_note"], None))
            st.session_state.pending = []
            st.rerun()
        if b2.button("Reject all"):
            out = st.session_state.copilot.decide("reject_all")
            st.session_state.chat.append(("assistant", out["approval_note"], None))
            st.session_state.pending = []
            st.rerun()

if not st.session_state.chat:
    st.write("Try one of these:")
    for ex in EXAMPLES:
        if st.button(ex):
            st.session_state.queued = ex
            st.rerun()

prompt = st.chat_input("Ask the copilot…") or st.session_state.pop("queued", None)
if prompt:
    st.session_state.chat.append(("user", prompt, None))
    with st.spinner("Agents working…"):
        handle(st.session_state.copilot.ask(prompt))
    st.rerun()

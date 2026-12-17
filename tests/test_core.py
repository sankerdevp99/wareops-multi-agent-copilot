"""Offline tests: warehouse model, simulator, typed tools, approval gate, routing graph and memory.

The LLM is replaced by ScriptedLLM, so these run in CI with no API key and no cost.
"""
from __future__ import annotations

import json

import pytest

from wareops.fleet_sim import simulate, task_minutes
from wareops.graph import Copilot
from wareops.llm import LLMResponse, ScriptedLLM, ToolCall
from wareops.tools import TOOLS, execute_action, run_tool, tools_for
from wareops.world import clock, make_warehouse, parse_clock


@pytest.fixture
def w():
    return make_warehouse()


# ---------------------------------------------------------------- world + simulator
def test_world_is_deterministic():
    a, b = make_warehouse(), make_warehouse()
    assert [(o.order_id, o.due_min, o.status) for o in a.orders.values()] == \
           [(o.order_id, o.due_min, o.status) for o in b.orders.values()]
    assert simulate(a)["late_count"] == simulate(b)["late_count"]


def test_clock_roundtrip():
    assert clock(0) == "06:00" and clock(135) == "08:15"
    assert parse_clock("08:15") == 135 and parse_clock("90") == 90


def test_reserved_never_exceeds_on_hand(w):
    for s in w.skus:
        assert w.available(s) >= 0


def test_baseline_has_problems_to_solve(w):
    r = simulate(w)
    assert r["late_count"] > 0 and r["blocked_by_stock"]
    assert r["scheduled_orders"] + len(r["blocked_by_stock"]) + len(r["no_robot_for_zone"]) == r["open_orders"]


def test_simulation_does_not_mutate(w):
    before = json.dumps([(r.robot_id, r.zone, r.status) for r in w.robots.values()])
    simulate(w, robots_offline=["AMR-01"], reassign={"AMR-02": "D"}, add_robots={"C": 2}, demand_scale=1.5)
    assert json.dumps([(r.robot_id, r.zone, r.status) for r in w.robots.values()]) == before
    assert len(w.orders) == 90


def test_more_robots_never_hurt(w):
    base = simulate(w)
    more = simulate(w, add_robots={"D": 1})
    assert more["late_count"] <= base["late_count"] and more["makespan_min"] <= base["makespan_min"]


def test_zone_without_robots_is_reported(w):
    r = simulate(w, robots_offline=["AMR-11", "AMR-12"])
    assert r["no_robot_for_zone"] and r["zones"]["D"]["robots_available"] == 0


def test_task_time_model():
    assert task_minutes("A", 10) == pytest.approx(2 * 30 / 48 + 2.5 + 1.0)


# ---------------------------------------------------------------- typed tools
def test_tool_ownership_and_schemas():
    assert {t.agent for t in TOOLS.values()} == {"order", "inventory", "fleet", "report"}
    for t in TOOLS.values():
        s = json.dumps(t.schema())
        assert "$ref" not in s and "$defs" not in s
        if t.kind == "action":
            assert t.description.startswith("PROPOSE")


def test_validation_errors_are_returned_not_raised(w):
    r = run_tool(w, "list_orders", {"limit": "lots"})
    assert r["ok"] is False and "limit" in r["error"]
    r = run_tool(w, "get_order", {"order_id": "SO-9999"})
    assert r["ok"] is False and "Unknown order" in r["error"]
    assert run_tool(w, "no_such_tool", {})["ok"] is False


def test_action_tools_never_change_the_warehouse(w):
    snap = make_warehouse()
    for name, args in [("expedite_order", {"order_id": "SO-5012", "reason": "t"}),
                       ("hold_order", {"order_id": "SO-5012", "reason": "t"}),
                       ("create_replenishment_request", {"sku": "SKU-1001", "qty": 50, "reason": "t"}),
                       ("relocate_sku", {"sku": "SKU-1003", "to_zone": "A", "reason": "t"}),
                       ("reassign_robot", {"robot_id": "AMR-03", "zone": "D", "reason": "t"}),
                       ("send_robot_to_charge", {"robot_id": "AMR-04", "reason": "t"})]:
        r = run_tool(w, name, args)
        assert r["ok"] and "proposed" in r, (name, r)
    assert simulate(w)["late_count"] == simulate(snap)["late_count"]
    assert w.orders["SO-5012"].priority == snap.orders["SO-5012"].priority
    assert w.skus["SKU-1003"].zone == snap.skus["SKU-1003"].zone and not w.replenishments


def test_action_precondition_checks(w):
    assert not run_tool(w, "reassign_robot", {"robot_id": "AMR-07", "zone": "D", "reason": "x"})["ok"]  # FAULT
    assert not run_tool(w, "relocate_sku", {"sku": "SKU-1001", "to_zone": "A", "reason": "x"})["ok"]   # already A
    assert not run_tool(w, "release_order", {"order_id": "SO-5012"})["ok"]                              # not held


def test_executing_an_approved_action(w):
    prop = run_tool(w, "reassign_robot", {"robot_id": "AMR-03", "zone": "D", "reason": "x"})["proposed"]
    base = simulate(w)["late_count"]
    execute_action(w, prop)
    assert w.robots["AMR-03"].zone == "D" and simulate(w)["late_count"] < base
    assert w.action_log[-1]["outcome"] == "EXECUTED"


def test_what_if_matches_executed_change(w):
    pred = run_tool(w, "simulate_what_if", {"relocate_skus": [{"sku": "SKU-1003", "zone": "A"}]})
    execute_action(w, run_tool(w, "relocate_sku", {"sku": "SKU-1003", "to_zone": "A", "reason": "x"})["proposed"])
    assert simulate(w)["late_count"] == pred["scenario"]["late_count"]


# ---------------------------------------------------------------- graph with a scripted LLM
def _route_then_finish(agent: str, task: str):
    """Supervisor stub: first call routes to `agent`, second call finishes with the specialist's result."""
    def json_fn(system, prompt):
        if "this request): (none)" in prompt:
            return {"next": agent, "task": task, "answer": ""}
        result = prompt.split("result:")[-1].split("\n\n")[0].strip()
        return {"next": "FINISH", "task": "", "answer": f"Done. {result}"}
    return json_fn


def _worker(calls_by_agent: dict):
    """Specialist stub: first turn makes the scripted tool calls, then summarises the results."""
    def policy(chat):
        agent = next(a for a in calls_by_agent if a.upper() in chat.system)
        if len(chat.history) == 1:
            return LLMResponse(text="", tool_calls=[ToolCall(None, n, a) for n, a in calls_by_agent[agent]])
        results = chat.history[-1][1]
        return LLMResponse(text=" | ".join(json.dumps(r)[:200] for _, r in results), tool_calls=[])
    return policy


def test_read_only_question_routes_and_answers(w):
    llm = ScriptedLLM(_worker({"inventory": [("get_stock", {"sku": "SKU-1001"})]}),
                      _route_then_finish("inventory", "stock of SKU-1001"))
    out = Copilot(llm, w).ask("How much SKU-1001 do we have?")
    assert out["status"] == "done" and out["route"] == ["inventory"]
    assert '"available": %d' % w.available("SKU-1001") in out["answer"]
    assert not w.action_log


def test_action_waits_for_approval_then_executes(w):
    llm = ScriptedLLM(_worker({"fleet": [("reassign_robot", {"robot_id": "AMR-03", "zone": "D", "reason": "D late"})]}),
                      _route_then_finish("fleet", "move AMR-03 to D"))
    cp = Copilot(llm, w)
    out = cp.ask("Move AMR-03 to zone D")
    assert out["status"] == "awaiting_approval" and out["pending"][0]["tool"] == "reassign_robot"
    assert w.robots["AMR-03"].zone == "A"                       # nothing happened yet
    done = cp.decide("approve_all")
    assert done["status"] == "done" and w.robots["AMR-03"].zone == "D"
    assert "EXECUTED" in done["answer"] and w.action_log[-1]["outcome"] == "EXECUTED"


def test_rejected_action_changes_nothing(w):
    llm = ScriptedLLM(_worker({"order": [("hold_order", {"order_id": "SO-5012", "reason": "x"})]}),
                      _route_then_finish("order", "hold SO-5012"))
    cp = Copilot(llm, w)
    assert cp.ask("Hold SO-5012")["status"] == "awaiting_approval"
    out = cp.decide({"ACT-1": "reject"})
    assert w.orders["SO-5012"].status == "PENDING" and w.action_log[-1]["outcome"] == "REJECTED"
    assert "REJECTED" in out["answer"]


def test_new_message_auto_rejects_open_proposals(w):
    llm = ScriptedLLM(_worker({"order": [("hold_order", {"order_id": "SO-5012", "reason": "x"})]}),
                      _route_then_finish("order", "hold SO-5012"))
    cp = Copilot(llm, w)
    cp.ask("Hold SO-5012")
    cp.ask("Actually never mind")
    assert w.orders["SO-5012"].status == "PENDING"
    assert w.action_log and w.action_log[0]["outcome"] == "REJECTED"


def test_specialist_cannot_use_another_agents_tools(w):
    llm = ScriptedLLM(_worker({"report": [("reassign_robot", {"robot_id": "AMR-03", "zone": "D", "reason": "x"})]}),
                      _route_then_finish("report", "move a robot"))
    out = Copilot(llm, w).ask("Move AMR-03")
    assert out["status"] == "done" and w.robots["AMR-03"].zone == "A"
    assert out["hops"][0]["tool_calls"][0]["ok"] is False


def test_memory_across_turns(w):
    seen = []

    def json_fn(system, prompt):
        seen.append(prompt)
        return {"next": "FINISH", "task": "", "answer": "ok"}

    cp = Copilot(ScriptedLLM(json_fn=json_fn), w)
    cp.ask("What is the stock of the 6204 bearing?", thread_id="t1")
    cp.ask("Raise a request for it", thread_id="t1")
    assert "6204 bearing" in seen[-1]                     # turn 1 is visible to the supervisor in turn 2
    cp.ask("hello", thread_id="other")
    assert "6204" not in seen[-1]                         # threads are isolated
    assert len(cp.history("t1")) == 4


def test_supervisor_hop_budget_forces_finish(w):
    def json_fn(system, prompt):                          # a supervisor that never wants to stop
        return {"next": "report", "task": "kpis", "answer": ""}

    llm = ScriptedLLM(_worker({"report": [("get_shift_kpis", {})]}), json_fn)
    out = Copilot(llm, w, max_hops=3).ask("loop forever")
    assert out["status"] == "done" and len(out["route"]) == 3 and out["answer"]


def test_single_agent_baseline_has_same_gate(w):
    def policy(chat):
        if len(chat.history) == 1:
            return LLMResponse("", [ToolCall(None, "send_robot_to_charge", {"robot_id": "AMR-04", "reason": "low"})])
        return LLMResponse("Queued AMR-04 for charging, awaiting approval.", [])

    cp = Copilot(ScriptedLLM(policy), w, mode="single")
    assert len(tools_for(None)) == 19
    out = cp.ask("Charge AMR-04")
    assert out["status"] == "awaiting_approval" and w.robots["AMR-04"].status == "IDLE"
    cp.decide("approve_all")
    assert w.robots["AMR-04"].status == "CHARGING"


# ---------------------------------------------------------------- eval suite integrity
def test_scenario_gold_values_compute_and_are_nontrivial():
    from wareops.scenarios import SCENARIOS
    w0 = make_warehouse()
    for sc in SCENARIOS:
        for c in sc["checks"]:
            if c[0] in ("numbers", "text", "ids", "regex"):
                assert c[1](w0), sc["id"]
            elif c[0] in ("numbers_turn", "text_turn"):
                assert c[1] < len(sc["turns"]) and c[2](w0), sc["id"]
            elif c[0] == "proposed":
                assert sc.get("expects_action") and c[1] < len(sc["turns"]), sc["id"]
                assert TOOLS[c[2]].kind == "action"
            elif c[0] == "state":
                assert sc.get("expects_action")
                rejected = all(t["decision"] in (None, "reject_all") for t in sc["turns"])
                # approve -> the state must CHANGE (false before); reject -> it must stay as it was (true before)
                assert c[1](w0) is rejected, sc["id"]


def test_number_matching():
    from wareops.evaluate import has_number
    assert has_number("Late orders: 13 (was 5)", 13)
    assert has_number("on-time 79.0%", 79)
    assert has_number("1,250 units", 1250)
    assert not has_number("order SO-5013 and AMR-13", 13)        # IDs don't count as numbers

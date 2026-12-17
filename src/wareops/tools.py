"""Typed tools over the warehouse, grouped by the specialist agent that owns them.

Each tool has a pydantic argument model. That model gives the LLM its JSON schema and validates every
call before it runs, so a wrong type or an unknown ID comes back to the model as a clear error instead
of an exception.

Tools are either READ tools (run at once) or ACTION tools. An action tool never changes the warehouse:
it checks the request, then queues a *proposed action* that only `execute_action()` can apply, and
the graph calls that only after a human approves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from .fleet_sim import robot_ready_at, simulate
from .world import CHARGE_MIN, ZONES, Warehouse, clock, parse_clock

Zone = Literal["A", "B", "C", "D"]


# ====================================================================== argument models
class NoArgs(BaseModel):
    pass


class OrderId(BaseModel):
    order_id: str = Field(description="Sales order ID, e.g. SO-5012")


class ListOrdersArgs(BaseModel):
    status: Literal["PENDING", "PICKING", "PACKED", "SHIPPED", "ON_HOLD"] | None = Field(
        None, description="Only orders in this status")
    priority: Literal["EXPRESS", "STANDARD"] | None = Field(None, description="Only orders with this priority")
    due_before: str | None = Field(None, description="Only orders whose cut-off is at or before this time, 'HH:MM'")
    limit: int = Field(25, ge=1, le=100)


class OrderReason(BaseModel):
    order_id: str = Field(description="Sales order ID, e.g. SO-5012")
    reason: str = Field(description="Why this action is needed (shown to the approver)")


class SkuId(BaseModel):
    sku: str = Field(description="SKU ID, e.g. SKU-1004")


class SearchArgs(BaseModel):
    query: str = Field(description="Words from the product name or category, e.g. 'bearing 6204'")


class ReplenishArgs(BaseModel):
    sku: str = Field(description="SKU ID")
    qty: int = Field(gt=0, le=5000, description="Units to request from the supplier")
    reason: str = Field(description="Why (shown to the approver)")


class RelocateArgs(BaseModel):
    sku: str = Field(description="SKU ID")
    to_zone: Zone = Field(description="Target zone (A is nearest the dock, D farthest)")
    reason: str = Field(description="Why (shown to the approver)")


class RobotId(BaseModel):
    robot_id: str = Field(description="Robot ID, e.g. AMR-03")


class ReassignArgs(BaseModel):
    robot_id: str = Field(description="Robot ID, e.g. AMR-03")
    zone: Zone = Field(description="Zone the robot should work in")
    reason: str = Field(description="Why (shown to the approver)")


class ChargeArgs(BaseModel):
    robot_id: str = Field(description="Robot ID")
    reason: str = Field(description="Why (shown to the approver)")


class RobotZone(BaseModel):
    robot_id: str
    zone: Zone


class ZoneCount(BaseModel):
    zone: Zone
    count: int = Field(ge=1, le=10)


class SkuZone(BaseModel):
    sku: str
    zone: Zone


class WhatIfArgs(BaseModel):
    robots_offline: list[str] = Field(default_factory=list, description="Robot IDs that become unavailable")
    add_robots: list[ZoneCount] = Field(default_factory=list, description="Extra (rented) robots per zone")
    reassign: list[RobotZone] = Field(default_factory=list, description="Robots moved to another zone")
    relocate_skus: list[SkuZone] = Field(default_factory=list, description="SKUs re-slotted to another zone")
    demand_scale: float = Field(1.0, ge=1.0, le=2.0, description="Multiply pending order volume, e.g. 1.3 = +30%")


# ====================================================================== tool registry
@dataclass
class Tool:
    name: str
    agent: str                       # order | inventory | fleet | report
    kind: str                        # read | action
    description: str
    args: type[BaseModel]
    fn: Callable[[Warehouse, BaseModel], dict]

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": _flat_schema(self.args)}


def _flat_schema(model: type[BaseModel]) -> dict:
    """pydantic JSON schema with $refs inlined and noise removed (simpler for the LLM)."""
    raw = model.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            out = {}
            for k, v in node.items():
                if k == "title" or (k == "default" and v is None):
                    continue
                if k == "anyOf" and any(x.get("type") == "null" for x in v):   # Optional[X] -> X
                    rest = [walk(x) for x in v if x.get("type") != "null"]
                    if len(rest) == 1:
                        out.update(rest[0])
                        continue
                out[k] = walk(v)
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    schema = walk(raw)
    schema.setdefault("properties", {})
    return schema


TOOLS: dict[str, Tool] = {}


def tool(name: str, agent: str, kind: str, args: type[BaseModel], description: str):
    def deco(fn):
        TOOLS[name] = Tool(name, agent, kind, description, args, fn)
        return fn
    return deco


class ToolError(Exception):
    pass


def _order(w: Warehouse, oid: str):
    o = w.orders.get(oid.strip().upper())
    if o is None:
        raise ToolError(f"Unknown order '{oid}'. Order IDs look like SO-5001..SO-5090.")
    return o


def _sku(w: Warehouse, sid: str):
    s = w.skus.get(sid.strip().upper())
    if s is None:
        raise ToolError(f"Unknown SKU '{sid}'. Use search_skus to find the ID from a product name.")
    return s


def _robot(w: Warehouse, rid: str):
    r = w.robots.get(rid.strip().upper())
    if r is None:
        raise ToolError(f"Unknown robot '{rid}'. Robot IDs are AMR-01..AMR-{len(w.robots):02d}.")
    return r


def propose(w: Warehouse, agent: str, tool_name: str, args: dict, summary: str) -> dict:
    """Queue an action for human approval. Nothing in the warehouse changes here."""
    aid = f"ACT-{w.next_action_id}"
    w.next_action_id += 1
    return {"action_id": aid, "agent": agent, "tool": tool_name, "args": args, "summary": summary}


# ====================================================================== ORDER agent
def _order_view(w: Warehouse, o, alloc: dict | None = None) -> dict:
    alloc = alloc if alloc is not None else w.allocate()
    a = alloc.get(o.order_id)
    return {
        "order_id": o.order_id, "customer": o.customer, "priority": o.priority, "status": o.status,
        "cutoff": clock(o.due_min), "hold_reason": o.hold_reason,
        "lines": [{"sku": l.sku, "name": w.skus[l.sku].name, "qty": l.qty, "zone": w.skus[l.sku].zone}
                  for l in o.lines],
        "stock_allocation": ("NOT_OPEN" if a is None else "OK" if a["ok"] else "BLOCKED_BY_STOCK"),
        "shortages": a["short"] if a else [],
    }


@tool("get_order", "order", "read", OrderId,
      "Full details of one order: customer, priority, status, cut-off time, lines (SKU, qty, zone) and "
      "whether stock is allocated or the order is blocked by a shortage.")
def get_order(w: Warehouse, a: OrderId) -> dict:
    return _order_view(w, _order(w, a.order_id))


@tool("list_orders", "order", "read", ListOrdersArgs,
      "List orders filtered by status, priority and/or cut-off time, sorted by cut-off. Also returns the "
      "total count of matching orders.")
def list_orders(w: Warehouse, a: ListOrdersArgs) -> dict:
    rows = [o for o in w.orders.values()
            if (a.status is None or o.status == a.status) and (a.priority is None or o.priority == a.priority)
            and (a.due_before is None or o.due_min <= parse_clock(a.due_before))]
    rows.sort(key=lambda o: (o.due_min, o.order_id))
    return {"total_matching": len(rows),
            "orders": [{"order_id": o.order_id, "customer": o.customer, "priority": o.priority,
                        "status": o.status, "cutoff": clock(o.due_min), "lines": len(o.lines)}
                       for o in rows[:a.limit]]}


@tool("find_stock_blocked_orders", "order", "read", NoArgs,
      "Open orders that cannot be released for picking because stock is short, with the short SKUs. "
      "Stock is allocated to EXPRESS orders first, then by earliest cut-off.")
def find_stock_blocked_orders(w: Warehouse, a: NoArgs) -> dict:
    alloc = w.allocate()
    rows = [{"order_id": oid, "priority": w.orders[oid].priority, "cutoff": clock(w.orders[oid].due_min),
             "short": v["short"]} for oid, v in alloc.items() if not v["ok"]]
    return {"count": len(rows), "orders": rows}


@tool("expedite_order", "order", "action", OrderReason,
      "PROPOSE upgrading an order to EXPRESS so it is allocated stock and picked first. Needs human approval.")
def expedite_order(w: Warehouse, a: OrderReason) -> dict:
    o = _order(w, a.order_id)
    if o.status not in ("PENDING", "PICKING"):
        raise ToolError(f"{o.order_id} is {o.status}; only PENDING or PICKING orders can be expedited.")
    if o.priority == "EXPRESS":
        raise ToolError(f"{o.order_id} is already EXPRESS.")
    return {"proposed": propose(w, "order", "expedite_order", {"order_id": o.order_id},
                                f"Expedite {o.order_id} ({o.customer}) to EXPRESS: {a.reason}")}


@tool("hold_order", "order", "action", OrderReason,
      "PROPOSE putting an order ON_HOLD (it stops being picked and frees its stock). Needs human approval.")
def hold_order(w: Warehouse, a: OrderReason) -> dict:
    o = _order(w, a.order_id)
    if o.status not in ("PENDING", "PICKING"):
        raise ToolError(f"{o.order_id} is {o.status}; only PENDING or PICKING orders can be held.")
    return {"proposed": propose(w, "order", "hold_order", {"order_id": o.order_id, "reason": a.reason},
                                f"Put {o.order_id} ({o.customer}) on hold: {a.reason}")}


@tool("release_order", "order", "action", OrderId,
      "PROPOSE releasing an ON_HOLD order back to PENDING. Needs human approval.")
def release_order(w: Warehouse, a: OrderId) -> dict:
    o = _order(w, a.order_id)
    if o.status != "ON_HOLD":
        raise ToolError(f"{o.order_id} is {o.status}, not ON_HOLD.")
    return {"proposed": propose(w, "order", "release_order", {"order_id": o.order_id},
                                f"Release {o.order_id} ({o.customer}) from hold (was: {o.hold_reason})")}


# ====================================================================== INVENTORY agent
def _stock_view(w: Warehouse, s) -> dict:
    avail = w.available(s.sku)
    demand = w.open_demand(s.sku)
    return {"sku": s.sku, "name": s.name, "category": s.category, "zone": s.zone, "on_hand": s.on_hand,
            "reserved": w.reserved(s.sku), "available": avail, "pending_order_demand": demand,
            "shortfall": max(0, demand - avail), "reorder_point": s.reorder_point,
            "reorder_qty": s.reorder_qty, "below_reorder_point": avail < s.reorder_point,
            "unit_cost_inr": s.unit_cost, "supplier_lead_time_days": s.lead_time_days,
            "open_replenishment_requests": [r for r in w.replenishments if r["sku"] == s.sku]}


@tool("get_stock", "inventory", "read", SkuId,
      "Stock position of one SKU: on hand, reserved (held by orders being picked), available, demand "
      "from pending orders, shortfall, reorder point, zone, supplier lead time, open requests.")
def get_stock(w: Warehouse, a: SkuId) -> dict:
    return _stock_view(w, _sku(w, a.sku))


@tool("search_skus", "inventory", "read", SearchArgs,
      "Find SKUs by words in the product name or category. Use it to turn a product name into a SKU ID.")
def search_skus(w: Warehouse, a: SearchArgs) -> dict:
    words = [x for x in a.query.lower().replace("-", " ").split() if x]
    hits = [s for s in w.skus.values()
            if all(x in f"{s.name} {s.category} {s.sku}".lower().replace("-", " ") for x in words)]
    if not hits:  # fall back to any-word match
        hits = [s for s in w.skus.values()
                if any(x in f"{s.name} {s.category}".lower() for x in words if len(x) > 2)]
    return {"matches": [{"sku": s.sku, "name": s.name, "category": s.category, "zone": s.zone,
                         "available": w.available(s.sku)} for s in hits[:15]]}


@tool("list_low_stock", "inventory", "read", NoArgs,
      "SKUs whose available stock is below the reorder point or below the demand of pending orders, "
      "worst shortfall first.")
def list_low_stock(w: Warehouse, a: NoArgs) -> dict:
    rows = [_stock_view(w, s) for s in w.skus.values()]
    rows = [r for r in rows if r["below_reorder_point"] or r["shortfall"] > 0]
    rows.sort(key=lambda r: (-r["shortfall"], r["available"] - r["reorder_point"]))
    keep = ("sku", "name", "zone", "available", "pending_order_demand", "shortfall", "reorder_point",
            "reorder_qty", "supplier_lead_time_days")
    return {"count": len(rows), "skus": [{k: r[k] for k in keep} for r in rows]}


@tool("create_replenishment_request", "inventory", "action", ReplenishArgs,
      "PROPOSE a purchase/replenishment request to the supplier for a SKU. Needs human approval.")
def create_replenishment_request(w: Warehouse, a: ReplenishArgs) -> dict:
    s = _sku(w, a.sku)
    return {"proposed": propose(w, "inventory", "create_replenishment_request",
                                {"sku": s.sku, "qty": a.qty, "reason": a.reason},
                                f"Request {a.qty} x {s.sku} ({s.name}) from supplier, lead time "
                                f"{s.lead_time_days} days: {a.reason}")}


@tool("relocate_sku", "inventory", "action", RelocateArgs,
      "PROPOSE re-slotting a SKU to another zone (e.g. a fast mover closer to the dock). Needs human approval.")
def relocate_sku(w: Warehouse, a: RelocateArgs) -> dict:
    s = _sku(w, a.sku)
    if s.zone == a.to_zone:
        raise ToolError(f"{s.sku} is already in zone {a.to_zone}.")
    return {"proposed": propose(w, "inventory", "relocate_sku", {"sku": s.sku, "to_zone": a.to_zone},
                                f"Move {s.sku} ({s.name}) from zone {s.zone} to zone {a.to_zone}: {a.reason}")}


# ====================================================================== FLEET agent
def _sim_summary(r: dict, top: int = 15) -> dict:
    return {k: r[k] for k in ("open_orders", "scheduled_orders", "late_count", "express_late_count",
                              "on_time_pct", "makespan_min", "all_picked_by", "zones", "notes")} | {
        "late_orders": r["late_orders"][:top], "late_orders_total": len(r["late_orders"]),
        "blocked_by_stock_count": len(r["blocked_by_stock"]), "no_robot_for_zone": r["no_robot_for_zone"]}


@tool("get_fleet_status", "fleet", "read", NoArgs,
      "Every AMR robot (zone, status, battery, when it can start working) plus robots available per zone.")
def get_fleet_status(w: Warehouse, a: NoArgs) -> dict:
    robots = []
    for r in w.robots.values():
        ready = robot_ready_at(r)
        robots.append({"robot_id": r.robot_id, "zone": r.zone, "status": r.status, "battery_pct": r.battery,
                       "fault": r.fault, "available_from": None if ready is None else clock(ready),
                       "note": ("needs charge before work" if r.status != "CHARGING" and ready == CHARGE_MIN
                                else None)})
    per_zone = {z: {"assigned": sum(1 for r in w.robots.values() if r.zone == z),
                    "usable": sum(1 for r in w.robots.values() if r.zone == z and robot_ready_at(r) is not None)}
                for z in ZONES}
    return {"robots": robots, "per_zone": per_zone}


@tool("forecast_shift", "fleet", "read", NoArgs,
      "Simulate the rest of the shift with the current fleet: predicted late orders (worst first), on-time %, "
      "when picking finishes, and per-zone load and utilization.")
def forecast_shift(w: Warehouse, a: NoArgs) -> dict:
    return _sim_summary(simulate(w))


@tool("predict_order_eta", "fleet", "read", OrderId,
      "Predicted pick-complete time for one order vs its cut-off (from the shift simulation).")
def predict_order_eta(w: Warehouse, a: OrderId) -> dict:
    o = _order(w, a.order_id)
    r = simulate(w)
    eta = r["etas"].get(o.order_id)
    if eta is None:
        return {"order_id": o.order_id, "state": f"NOT_OPEN (status {o.status})"}
    return {"order_id": o.order_id, "priority": o.priority, **eta}


@tool("simulate_what_if", "fleet", "read", WhatIfArgs,
      "WHAT-IF analysis: re-run the shift simulation with changes (robots offline, extra robots, robots "
      "reassigned, SKUs re-slotted, more demand) and compare with the current forecast. Changes nothing.")
def simulate_what_if(w: Warehouse, a: WhatIfArgs) -> dict:
    base = simulate(w)
    r = simulate(w, robots_offline=[x.upper() for x in a.robots_offline],
                 add_robots={x.zone: x.count for x in a.add_robots},
                 reassign={x.robot_id.upper(): x.zone for x in a.reassign},
                 relocate={x.sku.upper(): x.zone for x in a.relocate_skus}, demand_scale=a.demand_scale)
    return {"scenario": _sim_summary(r),
            "baseline": {k: base[k] for k in ("late_count", "express_late_count", "on_time_pct", "makespan_min",
                                              "all_picked_by")},
            "change": {"late_count": r["late_count"] - base["late_count"],
                       "makespan_min": round(r["makespan_min"] - base["makespan_min"], 1)}}


@tool("reassign_robot", "fleet", "action", ReassignArgs,
      "PROPOSE moving a robot to work in another zone. Needs human approval.")
def reassign_robot(w: Warehouse, a: ReassignArgs) -> dict:
    r = _robot(w, a.robot_id)
    if r.zone == a.zone:
        raise ToolError(f"{r.robot_id} already works in zone {a.zone}.")
    if r.status == "FAULT":
        raise ToolError(f"{r.robot_id} is in FAULT ({r.fault}); it cannot be reassigned.")
    return {"proposed": propose(w, "fleet", "reassign_robot", {"robot_id": r.robot_id, "zone": a.zone},
                                f"Move {r.robot_id} from zone {r.zone} to zone {a.zone}: {a.reason}")}


@tool("send_robot_to_charge", "fleet", "action", ChargeArgs,
      "PROPOSE sending a robot to the charger now (it is unavailable for the charge time). Needs human approval.")
def send_robot_to_charge(w: Warehouse, a: ChargeArgs) -> dict:
    r = _robot(w, a.robot_id)
    if r.status in ("CHARGING", "FAULT"):
        raise ToolError(f"{r.robot_id} is {r.status}; it cannot be sent to charge.")
    return {"proposed": propose(w, "fleet", "send_robot_to_charge", {"robot_id": r.robot_id},
                                f"Send {r.robot_id} (battery {r.battery}%) to charge: {a.reason}")}


# ====================================================================== REPORT agent
@tool("get_shift_kpis", "report", "read", NoArgs,
      "Shift KPIs in one call: orders by status and priority, open/blocked/late counts, on-time %, picking "
      "finish time, low-stock SKU count, robots by status and zone utilization.")
def get_shift_kpis(w: Warehouse, a: NoArgs) -> dict:
    from collections import Counter

    r = simulate(w)
    low = list_low_stock(w, NoArgs())
    return {
        "orders_by_status": dict(Counter(o.status for o in w.orders.values())),
        "open_orders_by_priority": dict(Counter(o.priority for o in w.open_orders())),
        "open_orders": r["open_orders"], "blocked_by_stock": len(r["blocked_by_stock"]),
        "predicted_late": r["late_count"], "predicted_late_express": r["express_late_count"],
        "on_time_pct_of_scheduled": r["on_time_pct"], "all_picked_by": r["all_picked_by"],
        "worst_late_orders": r["late_orders"][:5],
        "low_stock_skus": low["count"],
        "robots_by_status": dict(Counter(x.status for x in w.robots.values())),
        "zone_utilization_pct": {z: v["utilization_pct"] for z, v in r["zones"].items()},
        "actions_executed_this_shift": len([x for x in w.action_log if x["outcome"] == "EXECUTED"]),
    }


@tool("get_action_log", "report", "read", NoArgs,
      "Every action proposed this shift and what happened to it (EXECUTED or REJECTED by the approver).")
def get_action_log(w: Warehouse, a: NoArgs) -> dict:
    return {"count": len(w.action_log), "actions": w.action_log}


# ====================================================================== runtime helpers
def tools_for(agent: str | None) -> list[Tool]:
    return [t for t in TOOLS.values() if agent is None or t.agent == agent]


def run_tool(w: Warehouse, name: str, args: dict) -> dict:
    """Validate and run one tool. Errors come back as {'ok': False, 'error': ...} for the model to fix."""
    t = TOOLS.get(name)
    if t is None:
        return {"ok": False, "error": f"Unknown tool '{name}'."}
    try:
        parsed = t.args.model_validate(args or {})
    except ValidationError as e:
        errs = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'args'}: {x['msg']}" for x in e.errors())
        return {"ok": False, "error": f"Invalid arguments for {name}: {errs}"}
    try:
        return {"ok": True, **t.fn(w, parsed)}
    except ToolError as e:
        return {"ok": False, "error": str(e)}


def execute_action(w: Warehouse, action: dict, approved_by: str = "human") -> dict:
    """Apply an APPROVED action. The only code path that changes the warehouse."""
    name, args = action["tool"], action["args"]
    if name == "expedite_order":
        w.orders[args["order_id"]].priority = "EXPRESS"
    elif name == "hold_order":
        o = w.orders[args["order_id"]]
        o.status, o.hold_reason = "ON_HOLD", args.get("reason")
    elif name == "release_order":
        o = w.orders[args["order_id"]]
        o.status, o.hold_reason = "PENDING", None
    elif name == "create_replenishment_request":
        rid = f"RR-{w.next_request_id}"
        w.next_request_id += 1
        w.replenishments.append({"request_id": rid, "sku": args["sku"], "qty": args["qty"], "status": "REQUESTED",
                                 "eta_days": w.skus[args["sku"]].lead_time_days})
    elif name == "relocate_sku":
        w.skus[args["sku"]].zone = args["to_zone"]
    elif name == "reassign_robot":
        w.robots[args["robot_id"]].zone = args["zone"]
    elif name == "send_robot_to_charge":
        r = w.robots[args["robot_id"]]
        r.status, r.charge_remaining_min = "CHARGING", int(CHARGE_MIN)
    else:
        raise ValueError(f"not an action tool: {name}")
    entry = {**action, "outcome": "EXECUTED", "approved_by": approved_by}
    w.action_log.append(entry)
    return entry


def reject_action(w: Warehouse, action: dict, rejected_by: str = "human") -> dict:
    entry = {**action, "outcome": "REJECTED", "approved_by": rejected_by}
    w.action_log.append(entry)
    return entry

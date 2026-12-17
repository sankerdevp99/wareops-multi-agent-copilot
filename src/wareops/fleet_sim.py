"""Deterministic picking simulator for the AMR fleet: forecasts the shift and answers what-if questions.

Model (deliberately simple, so every number an agent quotes can be checked by hand):
- Every order that is open and fully allocated (see `Warehouse.allocate`) becomes one pick task per
  line, in the zone where that SKU is slotted.
- A task takes round-trip travel (2 x zone distance / robot speed) + shelf time per line + time per unit.
- Robots only work in their assigned zone. Within a zone, tasks go in dispatch order (EXPRESS first,
  then earliest cut-off) to whichever robot is free first.
- A robot that is CHARGING starts when its charge ends; a robot below the battery threshold charges
  first; a FAULT robot does nothing.
- An order is done when its last line is picked + packing time. It is late if that is after its cut-off.

`simulate()` never changes the warehouse it is given: it works on a copy, so what-if runs are safe.
"""
from __future__ import annotations

import heapq

from .world import (CHARGE_MIN, LOW_BATTERY_PCT, PACK_MIN, PICK_MIN_PER_LINE, PICK_MIN_PER_UNIT,
                    PRIORITY_RANK, ROBOT_SPEED_M_PER_MIN, ZONES, Order, OrderLine, Robot, Warehouse, clock)


def task_minutes(zone: str, qty: int) -> float:
    return 2 * ZONES[zone] / ROBOT_SPEED_M_PER_MIN + PICK_MIN_PER_LINE + qty * PICK_MIN_PER_UNIT


def robot_ready_at(r: Robot) -> float | None:
    """Minute at which a robot can start picking, or None if it cannot work this shift."""
    if r.status == "FAULT":
        return None
    if r.status == "CHARGING":
        return float(r.charge_remaining_min)
    if r.battery < LOW_BATTERY_PCT:
        return CHARGE_MIN
    return 0.0


def apply_changes(w: Warehouse, *, robots_offline=(), add_robots=None, reassign=None,
                  demand_scale: float = 1.0, relocate=None) -> list[str]:
    """Apply what-if changes to a (copied) warehouse. Returns notes about anything ignored."""
    notes = []
    for rid, zone in (reassign or {}).items():
        if rid in w.robots and zone in ZONES:
            w.robots[rid].zone = zone
        else:
            notes.append(f"reassign {rid}->{zone} ignored (unknown robot or zone)")
    for rid in robots_offline:
        if rid in w.robots:
            w.robots[rid].status = "FAULT"
        else:
            notes.append(f"offline {rid} ignored (unknown robot)")
    for zone, n in (add_robots or {}).items():
        if zone not in ZONES:
            notes.append(f"add robots to {zone} ignored (unknown zone)")
            continue
        for k in range(int(n)):
            rid = f"SIM-{zone}{k + 1}"
            w.robots[rid] = Robot(rid, zone, "IDLE", 100)
    for sku, zone in (relocate or {}).items():
        if sku in w.skus and zone in ZONES:
            w.skus[sku].zone = zone
        else:
            notes.append(f"relocate {sku}->{zone} ignored (unknown SKU or zone)")
    if demand_scale and demand_scale > 1.0:
        base = [o for o in w.open_orders() if o.status == "PENDING"]
        extra = round((demand_scale - 1.0) * len(base))
        for k in range(extra):
            o = base[k % len(base)]
            clone_id = f"{o.order_id}-X{k // len(base) + 1}"
            w.orders[clone_id] = Order(clone_id, o.customer, o.priority, "PENDING", o.due_min,
                                       [OrderLine(l.sku, l.qty) for l in o.lines])
        # extra demand needs extra stock too, otherwise clones would just be 'blocked by stock'
        for s in w.skus.values():
            s.on_hand = int(s.on_hand * demand_scale) + 1
    return notes


def simulate(wh: Warehouse, *, robots_offline=(), add_robots=None, reassign=None,
             demand_scale: float = 1.0, relocate=None) -> dict:
    w = wh.copy()
    notes = apply_changes(w, robots_offline=robots_offline, add_robots=add_robots, reassign=reassign,
                          demand_scale=demand_scale, relocate=relocate)
    alloc = w.allocate()
    open_orders = w.open_orders()

    tasks: dict[str, list] = {z: [] for z in ZONES}
    for o in open_orders:
        if not alloc[o.order_id]["ok"]:
            continue
        for i, l in enumerate(o.lines):
            z = w.skus[l.sku].zone
            tasks[z].append(((PRIORITY_RANK[o.priority], o.due_min, o.order_id, i), o.order_id,
                             task_minutes(z, l.qty)))

    line_done: dict[str, float] = {}
    unserved: set[str] = set()
    zones_out = {}
    for z in ZONES:
        fleet = [(robot_ready_at(r), r.robot_id) for r in w.robots.values() if r.zone == z]
        fleet = [(t, rid) for t, rid in fleet if t is not None]
        heapq.heapify(fleet)
        busy = 0.0
        finish = 0.0
        for _, oid, dur in sorted(tasks[z]):
            if not fleet:
                unserved.add(oid)
                continue
            free_at, rid = heapq.heappop(fleet)
            end = free_at + dur
            heapq.heappush(fleet, (end, rid))
            busy += dur
            finish = max(finish, end)
            line_done[oid] = max(line_done.get(oid, 0.0), end)
        n = len(fleet)
        zones_out[z] = {"robots_available": n, "lines": len(tasks[z]), "busy_min": round(busy, 1),
                        "finish_min": round(finish, 1), "finish_time": clock(finish) if tasks[z] and n else None,
                        "utilization_pct": round(100 * busy / (n * finish), 1) if n and finish else 0.0}

    etas: dict[str, dict] = {}
    late = []
    for o in open_orders:
        if not alloc[o.order_id]["ok"]:
            etas[o.order_id] = {"state": "BLOCKED_BY_STOCK", "short": alloc[o.order_id]["short"]}
            continue
        if o.order_id in unserved:
            etas[o.order_id] = {"state": "NO_ROBOT_FOR_ZONE"}
            continue
        done = line_done.get(o.order_id, 0.0) + PACK_MIN
        rec = {"state": "SCHEDULED", "eta_min": round(done, 1), "eta": clock(done), "due": clock(o.due_min),
               "minutes_late": round(max(0.0, done - o.due_min), 1)}
        etas[o.order_id] = rec
        if done > o.due_min:
            late.append({"order_id": o.order_id, "priority": o.priority, "due": clock(o.due_min),
                         "eta": clock(done), "minutes_late": round(done - o.due_min, 1)})
    late.sort(key=lambda r: (-r["minutes_late"], r["order_id"]))
    scheduled = sum(1 for e in etas.values() if e["state"] == "SCHEDULED")
    blocked = sorted(k for k, e in etas.items() if e["state"] == "BLOCKED_BY_STOCK")
    no_robot = sorted(k for k, e in etas.items() if e["state"] == "NO_ROBOT_FOR_ZONE")
    makespan = max((e["eta_min"] for e in etas.values() if e["state"] == "SCHEDULED"), default=0.0)
    return {
        "open_orders": len(open_orders),
        "scheduled_orders": scheduled,
        "late_count": len(late),
        "express_late_count": sum(1 for r in late if r["priority"] == "EXPRESS"),
        "on_time_pct": round(100 * (scheduled - len(late)) / scheduled, 1) if scheduled else 0.0,
        "late_orders": late,
        "blocked_by_stock": blocked,
        "no_robot_for_zone": no_robot,
        "makespan_min": makespan,
        "all_picked_by": clock(makespan),
        "zones": zones_out,
        "etas": etas,
        "notes": notes,
    }

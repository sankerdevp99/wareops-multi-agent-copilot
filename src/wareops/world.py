"""The synthetic warehouse ("the WMS"): SKUs slotted in zones, customer orders, and an AMR fleet.

Everything is generated from a seed, so every run, test and benchmark scenario starts from the same
state. The agents never touch this object directly: they read and change it only through the typed
tools in `tools.py`, and every change goes through human approval first.

Time is measured in shift minutes: minute 0 is 06:00, the start of the shift.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

SHIFT_START_HOUR = 6
ZONES = {"A": 30, "B": 60, "C": 100, "D": 150}  # one-way travel distance dock -> zone, metres
ROBOT_SPEED_M_PER_MIN = 48.0                     # 0.8 m/s loaded
PICK_MIN_PER_LINE = 2.5                          # fixed time at the shelf per order line
PICK_MIN_PER_UNIT = 0.1                          # extra time per unit picked
PACK_MIN = 2.0                                   # packing after the last line arrives
CHARGE_MIN = 40.0                                # a full charge
LOW_BATTERY_PCT = 15                             # below this a robot must charge before working
PRIORITY_RANK = {"EXPRESS": 0, "STANDARD": 1}
OPEN_STATUSES = ("PENDING", "PICKING")           # orders that still need picking

CATALOG = {
    "Bearings": ["Ball bearing 6204", "Ball bearing 6205", "Taper roller bearing 30205",
                 "Pillow block UCP205", "Needle bearing NK20"],
    "Fasteners": ["Hex bolt M10x50 (box 50)", "Hex nut M10 (box 100)", "Spring washer M10 (box 100)",
                  "Anchor bolt M12", "Pop rivet 4mm (box 500)"],
    "Hydraulics": ["Hydraulic hose 1m", "Hydraulic hose 2m", "Quick coupler 1/2in", "Gear pump 10cc",
                   "Pressure gauge 0-250 bar"],
    "Electrical": ["Contactor 32A", "MCB 16A", "Proximity sensor M18", "Cable 2.5 sq mm (90m)",
                   "Limit switch LS-10"],
    "Packaging": ["Stretch film roll", "Corrugated box 40x30x30", "Packing tape 48mm", "Pallet wrap 500mm",
                  "Bubble wrap roll"],
    "Safety": ["Safety gloves (pair)", "Safety helmet", "Reflective vest", "Safety shoes size 9",
               "Ear plugs (box 200)"],
    "Lubrication": ["Grease cartridge 400g", "Gear oil 20L", "Chain lube spray", "Grease gun",
                    "Oil filter OF-12"],
    "Power transmission": ["V-belt B42", "Roller chain 10B-1 (5m)", "Sprocket 10B 20T", "Jaw coupling L-100",
                           "Timing belt HTD 8M"],
}
CUSTOMERS = ["Kaveri Auto Components", "Deccan Tools", "Coromandel Engineering", "Palar Pumps",
             "Vaigai Textiles", "Nilgiri Motors", "Adyar Electricals", "Marina Packaging",
             "Bhavani Agro Machines", "Tamira Fabrication", "Cauvery Foods", "Kongu Spinning Mills",
             "Sriperumbudur Assembly", "Hosur Precision", "Ennore Marine Services"]


def clock(minute: float) -> str:
    """Shift minute -> wall-clock 'HH:MM' (minute 0 = 06:00)."""
    m = int(round(minute))
    h = SHIFT_START_HOUR + m // 60
    return f"{h % 24:02d}:{m % 60:02d}"


def parse_clock(text: str) -> float:
    """'HH:MM' (06:00 = minute 0) or a plain number of minutes -> shift minute."""
    text = str(text).strip()
    if ":" in text:
        h, m = text.split(":", 1)
        return (int(h) - SHIFT_START_HOUR) * 60 + int(m)
    return float(text)


@dataclass
class Sku:
    sku: str
    name: str
    category: str
    zone: str
    on_hand: int
    reorder_point: int
    reorder_qty: int
    unit_cost: float
    lead_time_days: int


@dataclass
class OrderLine:
    sku: str
    qty: int


@dataclass
class Order:
    order_id: str
    customer: str
    priority: str          # EXPRESS | STANDARD
    status: str            # PENDING | PICKING | PACKED | SHIPPED | ON_HOLD
    due_min: int           # carrier cut-off, shift minutes
    lines: list[OrderLine]
    hold_reason: str | None = None


@dataclass
class Robot:
    robot_id: str
    zone: str
    status: str            # IDLE | WORKING | CHARGING | FAULT
    battery: int
    charge_remaining_min: int = 0
    fault: str | None = None


@dataclass
class Warehouse:
    skus: dict[str, Sku]
    orders: dict[str, Order]
    robots: dict[str, Robot]
    replenishments: list[dict] = field(default_factory=list)
    action_log: list[dict] = field(default_factory=list)
    next_action_id: int = 1
    next_request_id: int = 1

    def copy(self) -> "Warehouse":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ derived quantities
    def reserved(self, sku: str) -> int:
        """Units already allocated to orders being picked right now."""
        return sum(l.qty for o in self.orders.values() if o.status == "PICKING" for l in o.lines if l.sku == sku)

    def available(self, sku: str) -> int:
        return self.skus[sku].on_hand - self.reserved(sku)

    def open_demand(self, sku: str) -> int:
        """Units still wanted by PENDING orders (not yet reserved)."""
        return sum(l.qty for o in self.orders.values() if o.status == "PENDING" for l in o.lines if l.sku == sku)

    def open_orders(self) -> list[Order]:
        """Orders that still need picking, in dispatch order (EXPRESS first, then earliest cut-off)."""
        return sorted((o for o in self.orders.values() if o.status in OPEN_STATUSES),
                      key=lambda o: (PRIORITY_RANK[o.priority], o.due_min, o.order_id))

    def allocate(self) -> dict[str, dict]:
        """Allocate available stock to open orders in dispatch order.

        PICKING orders already hold reserved stock. PENDING orders take from what is available, in
        priority order; an order that cannot get every line in full is 'blocked by stock' and is not
        released to the robots. Returns {order_id: {"ok": bool, "short": [...]}}.
        """
        pool = {s: self.available(s) for s in self.skus}
        out: dict[str, dict] = {}
        for o in self.open_orders():
            if o.status == "PICKING":
                out[o.order_id] = {"ok": True, "short": []}
                continue
            short = []
            need: dict[str, int] = {}
            for l in o.lines:
                need[l.sku] = need.get(l.sku, 0) + l.qty
            for s, q in need.items():
                if pool[s] < q:
                    short.append({"sku": s, "needed": q, "available_for_this_order": max(pool[s], 0)})
            if not short:
                for s, q in need.items():
                    pool[s] -= q
            out[o.order_id] = {"ok": not short, "short": short}
        return out


# ====================================================================== generator
def make_warehouse(seed: int = 42) -> Warehouse:
    rng = random.Random(seed)
    names = [(cat, n) for cat, items in CATALOG.items() for n in items]
    rng.shuffle(names)
    skus: dict[str, Sku] = {}
    # Popularity rank = position after the shuffle. Slotting is mostly sensible (fast movers near the
    # dock) but three fast movers were left in far zone D: a realistic slotting mistake for the agents
    # to find.
    zones_by_rank = ["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10
    for misplaced_rank, swap_rank in ((2, 31), (5, 34), (8, 37)):
        zones_by_rank[misplaced_rank], zones_by_rank[swap_rank] = zones_by_rank[swap_rank], zones_by_rank[misplaced_rank]
    for rank, (cat, name) in enumerate(names):
        sid = f"SKU-{1001 + rank}"
        rp = rng.choice([20, 30, 40, 50, 60])
        skus[sid] = Sku(sku=sid, name=name, category=cat, zone=zones_by_rank[rank],
                        on_hand=rng.randint(rp * 2, rp * 8), reorder_point=rp, reorder_qty=rp * 4,
                        unit_cost=round(rng.uniform(40, 4500), 2), lead_time_days=rng.choice([2, 3, 5, 7, 10]))

    weights = [1.0 / (1 + 0.12 * r) for r in range(len(names))]   # zipf-like demand
    sku_ids = list(skus)
    orders: dict[str, Order] = {}
    for i in range(90):
        oid = f"SO-{5001 + i}"
        express = rng.random() < 0.2
        raw_due = rng.randrange(30, 121, 15) if express else rng.randrange(60, 241, 15)
        due = max(15, int(round(raw_due * 0.6 / 15)) * 15)   # carrier cut-offs in the first ~2.5 h
        n_lines = rng.choice([1, 1, 2, 2, 2, 3, 3, 4])
        picked = []
        while len(picked) < n_lines:
            s = rng.choices(sku_ids, weights=weights)[0]
            if s not in picked:
                picked.append(s)
        lines = [OrderLine(s, rng.choice([1, 2, 2, 4, 5, 6, 10, 12, 20])) for s in picked]
        status = rng.choices(["PENDING", "PICKING", "PACKED", "SHIPPED"], weights=[70, 12, 9, 9])[0]
        orders[oid] = Order(oid, rng.choice(CUSTOMERS), "EXPRESS" if express else "STANDARD", status, due, lines)
    for oid, reason in (("SO-5017", "Credit limit exceeded - awaiting finance"),
                        ("SO-5063", "Customer asked to combine with next order")):
        orders[oid].status, orders[oid].hold_reason = "ON_HOLD", reason

    # A few deliberate stock problems so shortages exist (stock is set relative to real demand).
    def demand(s: str) -> int:
        return sum(l.qty for o in orders.values() if o.status in ("PENDING", "PICKING") for l in o.lines if l.sku == s)

    by_demand = sorted(skus, key=lambda s: -demand(s))
    for s in (by_demand[1], by_demand[4], by_demand[9]):
        skus[s].on_hand = max(0, int(demand(s) * 0.55))       # short: ~half of what open orders need
    for s in (by_demand[14], by_demand[22]):
        skus[s].on_hand = max(0, skus[s].reorder_point // 3)  # low stock, below reorder point
    for s in skus:                                            # never below what PICKING orders hold
        held = sum(l.qty for o in orders.values() if o.status == "PICKING" for l in o.lines if l.sku == s)
        skus[s].on_hand = max(skus[s].on_hand, held)

    robots: dict[str, Robot] = {}
    plan = ["A"] * 4 + ["B"] * 3 + ["C"] * 3 + ["D"] * 2
    for i, z in enumerate(plan, start=1):
        rid = f"AMR-{i:02d}"
        robots[rid] = Robot(rid, z, rng.choice(["IDLE", "WORKING", "WORKING"]), rng.randint(45, 98))
    robots["AMR-04"].battery, robots["AMR-04"].status = 12, "IDLE"                 # needs a charge first
    robots["AMR-07"].status, robots["AMR-07"].fault = "FAULT", "Lidar obstruction - awaiting technician"
    robots["AMR-11"].status, robots["AMR-11"].battery, robots["AMR-11"].charge_remaining_min = "CHARGING", 30, 35
    return Warehouse(skus=skus, orders=orders, robots=robots)

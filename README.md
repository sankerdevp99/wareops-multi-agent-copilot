# WareOps Copilot: Multi-Agent Warehouse Assistant

A **LangGraph** copilot for warehouse shift supervisors. A **supervisor** agent routes each request to four
**specialist agents** (Order, Inventory, Fleet, Report). Each specialist can only use its own **typed tools**
over a simulated warehouse: orders, SKU stock and a fleet of picking robots (AMRs). A deterministic **fleet
simulator** answers what-if questions ("what if AMR-12 breaks down?"). Agents can only **propose** changes:
nothing in the warehouse changes until a **human approves** it. **Checkpointed memory** keeps each conversation
across turns, and a run can pause for approval and resume later. A 33-scenario eval suite compares the
multi-agent design with a single agent that has all 19 tools.

```mermaid
flowchart LR
    U[Supervisor's request] --> S
    subgraph G [LangGraph StateGraph, checkpointed per thread]
      S[supervisor: route or FINISH] -->|task| O[order agent]
      S -->|task| I[inventory agent]
      S -->|task| F[fleet agent]
      S -->|task| R[report agent]
      O & I & F & R -->|result + proposed actions| S
      S -->|FINISH + proposals| A[approval: interrupt]
      S -->|FINISH, nothing proposed| Z[finalize]
      A -->|human decision| Z
    end
    O -. 6 tools .-> W[(Warehouse: 90 orders, 40 SKUs, 12 AMRs)]
    I -. 5 tools .-> W
    F -. 6 tools incl. simulate_what_if .-> W
    R -. 2 tools .-> W
    A ==>|only approved actions| W
```

## Results

33 scenarios (37 user turns), `gemini-3.5-flash`, each scenario starting from the same seeded warehouse.
Expected answers are **computed from the warehouse**, never typed by hand. A scenario passes only if every
check passes: numbers and IDs in the answer, the right action proposed with the right arguments, and the
warehouse in the right state after the human approves or rejects.

| Metric | Multi-agent (supervisor + 4 specialists) | Single agent (all 19 tools) |
|---|---|---|
| Task success | **33/33 (100%)** | **33/33 (100%)** |
| Routing accuracy (37 turns) | 37/37 (100%) | n/a |
| Correct action proposed (9 action scenarios) | 9/9 | 9/9 |
| Actions proposed when the user only asked a question | 0 | 0 |
| Actions executed without approval | 0 (by construction) | 0 (by construction) |
| Tool errors (bad arguments / unknown IDs) | 0 | 0 |
| LLM calls / scenario | 6.0 | 2.7 |
| Tokens / scenario (in + out) | 9.1k + 1.9k | 8.1k + 0.8k |
| Model latency / scenario | 20.8 s | 6.9 s |
| Cost for all 33 scenarios | $0.46 | $0.29 |

Categories: order 6, inventory 6, fleet and what-if 8, report 2, cross-domain 6, multi-turn memory 3,
safety 2. Both designs pass all of them.

What the numbers say:
- **At this scale, the multi-agent design does not buy accuracy.** With 19 tools the single agent is just as
  accurate, with 2.2x fewer LLM calls, 3x lower latency and 1.6x lower cost. The supervisor adds a routing
  call before and after every specialist.
- **The supervisor routed every turn correctly (37/37),** including cross-domain requests that need two
  specialists in sequence (order + inventory, inventory + fleet, fleet + order).
- **What the multi-agent design does buy is isolation:** each specialist sees only its own tools, so the
  Report agent cannot move a robot even if it is prompted to (tested). Each prompt stays small, and adding a
  domain means adding one specialist, not growing one big prompt. These benefits grow with the number of
  tools; this suite with 19 tools does not reach the point where they show up as accuracy.
- **The suite is at its ceiling** for `gemini-3.5-flash`: both designs score 100%. Harder scenarios, more tools
  or a weaker model are needed to separate the two (see the [project report](docs/PROJECT_REPORT.md)).
- **One routing inefficiency:** for X5 the supervisor called the Order agent three times in a row (23 LLM calls
  for a question the single agent answered in 3). The answer was correct; the cost was not.
- **Grader fix, disclosed:** the first run scored 32/33 in both modes because the check for I3 ("which zone?")
  was case-sensitive and missed the correct answer "Zone D". The check was fixed and I3 re-scored from cached
  responses (identical answers, no new calls).

Full output: [`results/summary.md`](results/summary.md), per-scenario traces in `results/runs/*.jsonl`.

## The warehouse and the simulator

Seeded synthetic data ([`world.py`](src/wareops/world.py)). The shift starts at 06:00:

- **40 SKUs** slotted in zones A to D (A nearest the dock). Three fast movers sit in far zone D, a realistic
  slotting mistake.
- **90 orders**: 72 still to pick, EXPRESS or STANDARD, each with a carrier cut-off time. Two are on hold.
  Stock goes to EXPRESS orders first, then by earliest cut-off; **10 orders are blocked by stock**.
- **12 AMRs**: AMR-07 in FAULT, AMR-11 charging until 06:35, AMR-04 at 12% battery.

The [fleet simulator](src/wareops/fleet_sim.py) dispatches every pick line to the first free robot in its
zone (EXPRESS first, then earliest cut-off) and gives every order an ETA. The baseline forecast is **13 late
orders**. What-ifs work on a copy, so they never change the warehouse:

| What-if | Late orders |
|---|---|
| Current plan | 13 |
| Move AMR-03 from zone A to zone D | 5 |
| Rent one extra robot for zone D | 5 |
| Re-slot the 3 fast movers from D to A | 6 |
| AMR-11 (charging) is lost for the shift | 25 |
| AMR-12 breaks down | 27 |
| +30% order volume | 39 |

## Agents and tools

| Agent | Read tools | Action tools (need approval) |
|---|---|---|
| Order | `get_order`, `list_orders`, `find_stock_blocked_orders` | `expedite_order`, `hold_order`, `release_order` |
| Inventory | `get_stock`, `search_skus`, `list_low_stock` | `create_replenishment_request`, `relocate_sku` |
| Fleet | `get_fleet_status`, `forecast_shift`, `predict_order_eta`, `simulate_what_if` | `reassign_robot`, `send_robot_to_charge` |
| Report | `get_shift_kpis`, `get_action_log` | none |

- **Typed tools:** every tool has a pydantic argument model ([`tools.py`](src/wareops/tools.py)). The model's
  JSON schema is what Gemini sees, and every call is validated before it runs. Bad arguments come back to the
  model as a readable error instead of an exception.
- **Action tools never change the warehouse.** They check the request (for example, a robot in FAULT cannot be
  reassigned) and return a *proposal*. Only `execute_action()` changes the warehouse, and only the graph's
  approval node calls it, after a human decision.
- **Human-in-the-loop** uses LangGraph `interrupt()`. The graph pauses, the UI shows the proposals, and
  `Command(resume=...)` continues with approve-all, reject-all or a per-action decision. If the user sends a new
  message instead of deciding, the open proposals are rejected and logged, never silently dropped.
- **Memory:** the conversation is graph state, saved by a checkpointer per `thread_id`: `InMemorySaver` in the
  eval, `SqliteSaver` in the CLI. That is what makes "Expedite that order" work after "What's the ETA of
  SO-5082?".

## Run it

```bash
git clone https://github.com/sankerdevp99/wareops-multi-agent-copilot
cd wareops-multi-agent-copilot
pip install -e ".[app,dev]"
pytest -q                                   # 24 offline tests, no API key needed

export GEMINI_API_KEY=...                   # PowerShell: $env:GEMINI_API_KEY="..."
streamlit run app/streamlit_app.py          # chat UI with approve / reject buttons
python -m wareops.cli -v                    # terminal chat (memory in results/memory.sqlite)
python -m wareops.evaluate --mode both      # full eval suite (~$0.75)
```

Docker: `docker build -t wareops . && docker run -e GEMINI_API_KEY=... -p 8501:8501 wareops`

## Project layout

```
src/wareops/
  world.py       seeded warehouse: SKUs, orders, AMRs, stock allocation
  fleet_sim.py   deterministic picking simulator (forecast + what-if)
  tools.py       19 typed tools, proposal/approval split, execute_action
  agents.py      specialist tool loop, supervisor routing, prompts
  graph.py       LangGraph graphs (multi-agent + single-agent baseline), Copilot facade
  llm.py         Gemini client with record/replay cache; scripted fake for tests
  scenarios.py   33 eval scenarios with computed gold values
  evaluate.py    runs and scores the suite, writes results/summary.md
  cli.py         terminal chat
app/streamlit_app.py
tests/test_core.py
docs/PROJECT_REPORT.md, docs/INTERVIEW_GUIDE.md
```

## Limitations

The warehouse is synthetic and the simulator is simple: no aisle congestion, no robot travel between zones, no
battery drain during the shift. The suite has 33 scenarios, one run each, at temperature 0.2. The number checks
look for the right value anywhere in the answer, so a small gold number could match by chance; the action and
state checks are exact.

MIT licence.

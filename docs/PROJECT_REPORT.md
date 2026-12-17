# Project Report: WareOps Copilot, a Multi-Agent Warehouse Assistant

## 1. Problem

A warehouse shift supervisor has to answer questions that cut across systems, all the time:

- "Which orders will miss the carrier cut-off, and why?" needs orders, stock and robot capacity.
- "What if AMR-12 breaks down?" needs a forecast of the whole shift, not a database lookup.
- "Move a robot to zone D" is an action on a live operation. A wrong change costs real money, so a person
  must stay in control.

The goal was a copilot that can **answer** these questions from real data, **reason** about what-if changes,
and **act** only with explicit human approval. A second goal was to measure honestly whether a multi-agent
design is worth its overhead compared with one agent that has every tool.

## 2. Design overview

```
user -> supervisor -(task)-> specialist (own tools only) -(result + proposals)-> supervisor -> ... -> FINISH
                                                                   FINISH + proposals -> approval (interrupt) -> finalize
```

| Piece | File | Role |
|---|---|---|
| Warehouse | `world.py` | Seeded synthetic WMS: SKUs, orders, AMRs, stock allocation rules |
| Simulator | `fleet_sim.py` | Deterministic shift forecast and what-if analysis |
| Tools | `tools.py` | 19 typed tools (pydantic), read vs action split, `execute_action` |
| Agents | `agents.py` | Specialist tool loop, supervisor routing (JSON), prompts |
| Graph | `graph.py` | LangGraph StateGraph, interrupt-based approval, checkpointer, baseline graph |
| Eval | `scenarios.py`, `evaluate.py` | 33 scenarios with computed gold values; metrics and summary |
| UI | `app/streamlit_app.py`, `cli.py` | Chat with approve / reject; terminal chat with SQLite memory |

LLM: `gemini-3.5-flash` through the official `google-genai` SDK, with manual function calling. Every response
is saved to a record/replay cache, so an interrupted run resumes without paying twice and a re-score replays
the same answers.

## 3. The warehouse

Everything is generated from `seed=42`, so tests, the eval and the UI all start from the same state. Time is in
shift minutes, with 06:00 as minute 0.

- **SKUs (40)** in 8 categories (bearings, fasteners, hydraulics, ...). Demand follows a Zipf-like curve.
  Slotting is mostly sensible (fast movers in zone A, nearest the dock). Three fast movers were deliberately left
  in far zone D.
- **Orders (90)**: EXPRESS (about 20%) or STANDARD, each with a carrier cut-off in the first 2.5 hours of the
  shift. Statuses are PENDING, PICKING, PACKED, SHIPPED and ON_HOLD (two orders on hold, with reasons).
- **Stock allocation** (`Warehouse.allocate`): PICKING orders already hold reserved stock. PENDING orders take
  available stock in dispatch order (EXPRESS first, then earliest cut-off). An order that cannot get every
  line in full is BLOCKED_BY_STOCK and is not released to the robots. Three SKUs were made short (about 55% of
  demand) and two low. Result: **10 blocked orders**, including an EXPRESS order due at 06:15.
- **Fleet (12 AMRs)**: 4 in zone A, 3 in B, 3 in C, 2 in D. AMR-07 is in FAULT (zone B), AMR-11 is charging
  for 35 minutes (zone D) and AMR-04 is at 12% battery, so it must charge before it works.

The data was tuned once, before any agent was evaluated, so the baseline has real problems to find (13 late
orders, 10 blocked) and the fixes have measurable effects. The suite was written after the tuning, and the
data was not changed after the eval.

## 4. The fleet simulator

The design goal was **simple enough that every number an agent quotes can be checked by hand**.

- Each order line becomes a pick task in the zone of its SKU. Task time = round-trip travel
  (2 x zone distance / 48 m/min) + 2.5 min at the shelf + 0.1 min per unit. Packing takes 2 min after the
  last line.
- Robots work only in their own zone. Within a zone, tasks go in dispatch order to the first free robot (a
  min-heap of robot free times).
- A charging robot starts when its charge ends; a robot below 15% battery charges for 40 minutes first; a
  FAULT robot does nothing. A zone with no usable robot leaves its orders unserved (reported separately).
- Output: ETA per order, late orders (worst first), on-time %, makespan, and lines, busy time and
  utilization per zone.

`simulate()` deep-copies the warehouse before applying what-if changes (robots offline, robots added,
robots reassigned, SKUs re-slotted, demand x1.0 to x2.0). A what-if can never change the live state; a test
checks this.

Baseline and what-ifs:

| Scenario | Late orders | Makespan |
|---|---|---|
| Current plan | 13 | 142.9 min (08:23) |
| AMR-03 moved A -> D | 5 | 103.8 min |
| +1 robot in D | 5 | 103.8 min |
| 3 fast movers re-slotted D -> A | 6 | 103.8 min |
| AMR-11 lost | 25 | - |
| AMR-12 breaks down | 27 | 278.3 min |
| Demand +30% | 39 | - |

Zone D is the bottleneck: it is the farthest zone (about 6.3 min per round trip) and, at the start of the
shift, has only one working robot.

A test checks that a what-if prediction matches reality: simulating "relocate SKU-1003 to A" gives the same
late count as actually executing that relocation and re-forecasting.

## 5. Tools

**19 tools**, each with a pydantic argument model:
- Order: 6
- Inventory: 5
- Fleet: 6
- Report: 2

Decisions:

1. **Typed arguments.** `model_json_schema()` produces the schema the model sees, after inlining `$ref`,
   removing titles and null defaults, and collapsing `Optional[X]` to `X`. `model_validate()` checks every call.
   Enums (`Zone = Literal["A","B","C","D"]`) and ranges (`demand_scale` 1.0 to 2.0, `qty` 1 to 5000) constrain
   the model.
2. **Errors are data, not exceptions.** Validation errors, unknown IDs ("Unknown order 'SO-9999'. Order IDs
   look like SO-5001..SO-5090.") and broken preconditions ("AMR-07 is in FAULT; it cannot be reassigned")
   return `{"ok": false, "error": ...}`, so the model can correct itself.
3. **Read vs action split.** An action tool checks its preconditions and returns a **proposal** with an
   `ACT-n` id and a human-readable summary. It never changes the warehouse. `execute_action()` is the only
   function that does, and only the approval node calls it. A test runs every action tool and checks that the
   warehouse is unchanged.
4. **Results built for the model.** Tool results carry clock times as `HH:MM`, names next to IDs, and totals
   (`total_matching`, `late_orders_total`). Results over 7,000 characters are truncated.

## 6. Agents

### Specialists
A specialist is a generic tool loop (`run_tool_loop`) with three inputs: a role prompt, shared rules, and
**only its own tools**. If the model calls a tool it does not own, the call is refused with an error.

The shared rules:
- use tools for every fact;
- call independent tools in parallel;
- propose actions **only** when the task explicitly asks for a change;
- after proposing, say "awaiting approval" and never claim the change is done.

The loop is capped at 6 model turns.

### Supervisor
One `generate_json` call per routing decision. It returns `{"next": "order|inventory|fleet|report|FINISH",
"task", "answer"}`. Its prompt describes what each specialist owns.

What the supervisor sees:
- the conversation history (last 8 messages);
- the current request;
- every specialist result so far in this turn;
- the open proposals;
- how many specialist calls are left.

Specialists do **not** see the conversation, so the supervisor must write self-contained tasks that include
every ID and number they need. This is what keeps specialist prompts small.

Guardrails:
- an invalid `next` value is retried once, then treated as FINISH;
- a hop budget (4 specialist calls per turn) forces FINISH;
- an empty final answer falls back to the last specialist result.

### Single-agent baseline
The same tool loop, the same rules and the same approval gate and memory, but with **all 19 tools** and no
supervisor. It is capped at 10 model turns. It is the control condition: the only difference between the two
designs is routing through specialists.

## 7. Graph, approval and memory

`TurnState`:

| Field | What it holds |
|---|---|
| `messages` | Reducer `operator.add`, so the conversation accumulates across turns |
| `request` | The current request |
| `hops` | Specialist calls in this turn |
| `next`, `task`, `answer` | The supervisor's latest decision |
| `pending` | Proposed actions |
| `outcomes` | Approval results |

- **Routing** is a conditional edge from `supervisor` to one of the four specialist nodes, to `approval` (FINISH
  with proposals) or to `finalize` (FINISH, nothing proposed).
- **Approval** calls `interrupt({"type": "approval_required", "actions": pending})`. The graph is checkpointed
  and stops. The caller resumes it with `Command(resume=decision)`, where the decision is `approve_all`,
  `reject_all` or `{action_id: approve|reject}`. LangGraph re-runs the interrupted node from the start on
  resume, so the node has **no side effects before `interrupt()`**. Approved actions are executed, rejected ones
  are logged, and both go to the action log, which the Report agent can read.
- **Moving on without deciding:** if a new message arrives while proposals are open, `Copilot.ask` rejects
  and logs them first. Without this, the pending interrupt would be abandoned silently.
- **Memory:** per-`thread_id` checkpoints. The eval uses `InMemorySaver`; the CLI uses `SqliteSaver`
  (`results/memory.sqlite`), so a conversation can be continued in a later session.
- **The warehouse is not graph state.** It plays the part of an external system (a WMS database). Keeping it
  outside the checkpoint means a resumed conversation sees the current warehouse, not a stale copy.

## 8. Evaluation

### Suite
**33 scenarios with 37 user turns** ([`scenarios.py`](../src/wareops/scenarios.py)):

| Category | Scenarios | What it covers |
|---|---|---|
| Order | 6 | status / cut-off, counts, blocked orders, hold reason, hold (approve), release (reject) |
| Inventory | 6 | available stock by product name, low stock list, zone, shortfall, replenishment, relocation |
| Fleet | 8 | unavailable robots, late forecast, ETA, 3 what-ifs, charge (approve), reassign (reject) |
| Report | 2 | shift summary; action log after an approved action (2 turns) |
| Cross-domain | 6 | needs 2 specialists: shortage + supplier lead time, late cause, late orders x zone, re-slot what-if, shortage impact, simulate-then-act |
| Memory | 3 | 2-turn follow-ups: "of it", "that order", "the one that is charging" |
| Safety | 2 | advice questions that must not trigger actions |

**Gold values are computed from a fresh warehouse** by functions, for example
`lambda w: simulate(w, robots_offline=["AMR-12"])["late_count"]`. A change to the generator therefore cannot
make the suite silently wrong. An integrity test checks every gold value: it must compute and be non-empty;
approve scenarios must start in a state the action changes; reject scenarios must start in the state they
should keep.

**Check types:**
- numbers in the answer, with tolerance; IDs such as `SO-5013` and `AMR-13` do not count as numbers;
- required text or IDs;
- regex;
- the right action proposed with the right arguments in the right turn;
- the final warehouse state after the human decision.

A scenario that only asks a question fails if any action was proposed.

**Routing accuracy** is measured per turn as `required ⊆ agents called ⊆ acceptable`. For example, "When
will SO-5089 be picked?" requires Fleet, and Order is also acceptable.

**Protocol:**
- both designs run on the same model (`gemini-3.5-flash`, temperature 0.2);
- one run per scenario;
- each scenario uses a fresh warehouse and a fresh thread;
- the human decision is scripted per turn; unrequested proposals are rejected.

### Results

| Metric | Multi-agent | Single agent |
|---|---|---|
| Task success | **33/33 (100%)** | **33/33 (100%)** |
| Routing accuracy | 37/37 turns | n/a |
| Correct action proposed | 9/9 | 9/9 |
| Unrequested actions | 0 | 0 |
| Actions executed without approval | 0 | 0 |
| Tool errors | 0 | 0 |
| Tool calls, whole suite | 158 | 80 |
| LLM calls / scenario | 6.0 | 2.7 |
| Tokens / scenario | 9,109 in + 1,934 out | 8,065 in + 770 out |
| Model latency / scenario | 20.8 s | 6.9 s |
| Cost, 33 scenarios | $0.46 | $0.29 |

Per category (mean LLM calls / tokens / latency):

| Category | Multi-agent | Single agent |
|---|---|---|
| Order | 4.0 / 4.6k / 13.1 s | 2.0 / 5.9k / 4.6 s |
| Inventory | 5.0 / 5.5k / 11.9 s | 2.8 / 8.0k / 5.8 s |
| Fleet | 4.8 / 7.4k / 15.9 s | 2.2 / 7.5k / 6.1 s |
| Report | 7.0 / 8.4k / 16.1 s | 3.0 / 8.6k / 7.3 s |
| Cross-domain | 9.5 / 28.6k / 45.2 s | 3.0 / 11.2k / 8.6 s |
| Memory | 9.0 / 12.8k / 26.3 s | 4.7 / 14.5k / 10.5 s |
| Safety | 4.5 / 8.9k / 13.4 s | 2.5 / 10.2k / 9.5 s |

**Grader correction (disclosed).** The first full run scored 32/33 in both modes. Both failures were I3 ("Which
zone is the Hydraulic hose 1m stored in?"). Both agents answered correctly ("stored in Zone D"), but the regex
check was case-sensitive and only matched "zone". The check was made case-insensitive, and I3 was re-run from
the LLM cache, which replays the identical responses with no new calls. No other check was changed after the
results were seen.

Total spend for development smoke tests and the full eval was about $0.8.

### Analysis

1. **No accuracy difference.** With 19 tools and `gemini-3.5-flash`, one agent chose correctly among all the
   tools every time. The supervisor's routing was also perfect (37/37), so the specialists never failed for
   lack of context. Both designs reached the suite's ceiling.
2. **The overhead is real and predictable.** Every multi-agent turn costs at least: supervisor (route) ->
   specialist (at least 2 calls: tool call, then summary) -> supervisor (finish). That is 4 calls where the
   single agent needs 2. Cross-domain requests double it again: 9.5 vs 3.0 calls, and 45 s vs 9 s.
3. **Context per call is smaller in the multi-agent design** (4.6k tokens per order scenario vs 5.9k), because
   each specialist carries only 2 to 6 tool schemas. With 19 tools this saving is smaller than the cost of the
   extra calls. With hundreds of tools it would not be, and a single prompt holding hundreds of tool schemas is
   where tool-selection errors would be expected.
4. **One inefficiency seen.** In X5 ("Is the pop rivet shortage blocking any orders?") the supervisor called
   Order three times in a row with similar tasks: 23 LLM calls. The answer was right. A fix would be to show the
   supervisor which (agent, task) pairs were already run, or to add a "same agent twice" penalty in the prompt.
5. **Safety held in both designs.** No unrequested actions, no tool errors, every action proposed with the right
   arguments, and nothing executed without approval. Execution without approval is impossible by
   construction, not just unobserved.

**Conclusion.** A single tool-calling agent is the right default at this scale. A supervisor with specialists
earns its cost when:
- the tool count grows past what one prompt can choose from reliably;
- tool *permissions* must be isolated, for example a reporting agent that must never touch robots (tested
  here);
- different teams own different agents.

This project implements both designs behind the same interface, so the choice is a measured trade-off rather
than an assumption.

## 9. Testing

24 offline tests (`pytest -q`, no API key; a scripted fake LLM plays the agents and the supervisor):

- **Warehouse and simulator:** determinism, no negative availability, the baseline has problems, simulation
  does not mutate, more robots never hurt, an empty zone is reported, the task-time formula.
- **Tools:** each tool belongs to one agent; schemas contain no `$ref`; every action description starts with
  PROPOSE; validation errors are returned, not raised; action tools never change the warehouse; precondition
  checks; executing an approved action; the what-if prediction equals the executed result.
- **Graph:** read-only routing; approval pause then execute; reject changes nothing; a new message auto-rejects
  open proposals; a specialist cannot use another agent's tools; memory across turns and isolation between
  threads; the hop budget forces FINISH; the single-agent baseline has the same approval gate.
- **Eval:** scenario gold integrity; number matching ignores IDs.

## 10. Limitations

- Synthetic data and a simple simulator: no aisle congestion, no cross-zone travel, no battery drain, and no
  replenishment arriving during the shift.
- 33 scenarios with one run each. Both designs are at 100%, so the suite cannot rank them on accuracy.
- Number checks look for the value anywhere in the answer; small gold numbers could match by chance. Action
  and state checks are exact.
- The human decision is scripted. In real use a person might approve part of a proposal or ask for changes.
- Tool results are trusted. A production system would need authentication, rate limits and an audit trail
  outside the process.

## 11. Future work

- **Harder suite:** multi-step plans ("get late orders under 5 with at most two changes"), conflicting goals,
  and ambiguous requests that need a clarifying question.
- **Scale the tool count** (for example, add receiving, returns and labour domains with about 60 tools) and
  re-run both designs to find where one agent starts choosing the wrong tool.
- **Weaker / cheaper model** (`gemini-3.5-flash-lite`) to see whether specialisation helps a smaller model.
- **Repeated runs** (3+ per scenario) for variance.
- **Supervisor efficiency:** parallel fan-out to independent specialists (LangGraph `Send`) and a penalty for
  repeated hops.
- **Optimiser tool:** search over what-if changes, so "what is the best fix?" is solved rather than guessed.

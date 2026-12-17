# Interview Guide: WareOps Copilot (Multi-Agent Warehouse Assistant)

How to use this guide:
1. Read the pitches aloud until they come naturally.
2. Learn the concepts in section 2 well enough to explain them without notes.
3. Walk through the code in the order of section 3.
4. Practise the questions in section 4.

Every number here comes from `results/summary.md`.

## 1. Pitches

### 30 seconds
"I built a multi-agent copilot for warehouse shift supervisors in LangGraph with Gemini. A supervisor agent
routes each request to four specialists: orders, inventory, robot fleet and reporting. Each specialist has only
its own typed tools. A simulator answers what-if questions, like 'what if a robot breaks down'. Agents can only
propose changes: the graph pauses with a LangGraph interrupt until a human approves. I built a 33-scenario eval
with gold answers computed from the data. Both the multi-agent design and a single-agent baseline scored 100%,
and the single agent was 3x faster and cheaper. So my conclusion was that multi-agent isn't worth it at 19 tools,
and I can explain when it would be."

### 2 minutes (structure)
1. **Problem:** supervisors ask cross-system questions (why is this order late?), what-if questions, and want
   to act, but actions on a live warehouse need a human in control.
2. **World:** a seeded synthetic warehouse with 90 orders, 40 SKUs and 12 AMR robots, plus a deterministic
   simulator. The baseline forecast is 13 late orders; moving one robot to zone D cuts it to 5.
3. **Architecture:** supervisor routing, 4 specialists, 19 pydantic-typed tools. Action tools only create
   proposals; one approval node executes them after `interrupt()`. A checkpointer gives memory per thread.
4. **Eval:** 33 scenarios, 37 turns, 7 categories. Gold values are computed, not hand-typed. Checks cover the
   numbers in the answer, the exact proposed action and the warehouse state after approval.
5. **Result:** both designs scored 33/33. The supervisor routed 37/37 turns correctly. There were 0 unrequested
   actions and 0 tool errors. Multi-agent cost 6.0 vs 2.7 LLM calls per scenario, 20.8 s vs 6.9 s, and $0.46 vs
   $0.29.
6. **Takeaway:** at this scale one agent is the right default; multi-agent pays off with many more tools,
   permission isolation or team ownership. I'd test that by scaling the tool count and using a weaker model.

## 2. Concepts you must be able to explain

- **Supervisor (router) pattern:** an LLM that decides which worker runs next and when to stop. Workers return
  results to it, not to the user. Other patterns: a fixed pipeline, a swarm or hand-off (workers pass control
  to each other), and hierarchical supervisors.
- **Why specialists:** smaller prompts, fewer tools per decision, tool permissions isolated per agent,
  independent ownership and testing. The cost: extra LLM calls for routing, extra latency, and context lost in
  hand-offs (the supervisor must write self-contained tasks).
- **Tool / function calling:** the model returns a structured call (`name` + JSON `args`), my code runs it and
  sends back the result, and the loop repeats until the model answers in text. I used manual function calling
  (automatic calling disabled) so I can validate, gate and log every call.
- **Typed tools:** pydantic models → JSON schema for the model; `model_validate` on every call; errors returned
  as data so the model can fix the call.
- **Human-in-the-loop with `interrupt()`:** the node calls `interrupt(payload)`; the graph saves a checkpoint
  and stops; the caller resumes it with `Command(resume=value)`, and `interrupt()` returns that value. The node
  re-runs from the top on resume, so there must be **no side effects before `interrupt()`**.
- **Checkpointer / memory:** the graph state is saved after every step, keyed by `thread_id`. `InMemorySaver`
  is used for tests and eval, `SqliteSaver` for persistence. A reducer (`operator.add`) makes `messages`
  accumulate across turns. This is short-term (conversation) memory; long-term memory would be a store across
  threads.
- **Proposal vs execution:** the agent decides *what* to do; deterministic code decides *whether* it may
  (preconditions), and a human decides *if* it happens. The LLM never holds a function that changes state.
- **Discrete-event-style simulation:** a heap of robot free times per zone; tasks in priority order go to the
  first free robot.
- **Eval design:** gold answers computed from the environment; multiple check types; routing measured as
  `required ⊆ called ⊆ acceptable`; a control condition (the single agent) that differs in one variable only.

## 3. Walking through the code (in this order)

1. `world.py`: the dataclasses, `allocate()` (EXPRESS first, then cut-off; partial = blocked) and
   `make_warehouse()` (the deliberate problems).
2. `fleet_sim.py`: `task_minutes`, `robot_ready_at` and the heap dispatch loop in `simulate()`. Note the
   copy-first design.
3. `tools.py`: the `@tool` registry, `_flat_schema`, one read tool (`get_stock`), one action tool
   (`reassign_robot`: precondition, then `propose`), `run_tool` (validation → errors as data) and
   `execute_action`, the only code that changes state.
4. `agents.py`: `COMMON_RULES`, `run_tool_loop` (own-tools check, proposal capture, step cap), the
   `SUPERVISOR_PROMPT` and `supervise()` (retry, hop budget, fallback).
5. `graph.py`: `TurnState`, the conditional edges, `_approval_node` (interrupt), `_finalize`, and in
   `Copilot` the `ask` (auto-reject), `decide` and `_run` (reads interrupts from `get_state`).
6. `scenarios.py` + `evaluate.py`: one scenario of each kind, `run_check`, `summarize`.
7. `tests/test_core.py`: how the scripted LLM plays both the supervisor and the specialists.

## 4. Likely questions and good answers

**Q1. Why build a multi-agent system if a single agent did as well?**
"I didn't know it would, so I measured it. I built the single agent as a control with the same tools, rules,
approval gate and memory, so routing was the only difference. At 19 tools, gemini-3.5-flash picks the right tool
every time, so specialists add nothing to accuracy and cost 2.2x the calls. I'd still keep the multi-agent
version for two reasons. First, permission isolation: the report agent cannot move a robot, and that's tested.
Second, it scales: adding a domain means adding one specialist. But if I were shipping this exact scope, I'd ship
the single agent."

**Q2. How does the supervisor decide?**
"One JSON call per step. It sees the conversation, the request, every specialist result so far, the open
proposals and how many hops are left, and returns next agent + task, or FINISH + answer. Specialists don't see
the conversation, so the supervisor has to write self-contained tasks with the IDs and numbers they need. If
the JSON is invalid it retries once; after 4 hops it is forced to finish."

**Q3. How did you measure routing accuracy?**
"Per turn, each scenario has a required set and an acceptable set of agents. A turn is correct if the agents
called include everything required and nothing outside the acceptable set. For 'when will SO-5089 be picked',
Fleet is required and Order is acceptable. 37 out of 37 turns were correct."

**Q4. How do you guarantee nothing happens without approval?**
"By construction, not by prompting. Action tools only validate the request and return a proposal. The only
function that changes the warehouse is `execute_action`, and only the approval node calls it, after
`interrupt()` returns the human's decision. Tests check that calling every action tool leaves the warehouse
unchanged, that a rejection changes nothing, and that a specialist can't call another agent's tools."

**Q5. What happens if the user ignores the approval and asks something else?**
"`Copilot.ask` checks for an open interrupt first and rejects those proposals, writing them to the action log.
Otherwise the pending interrupt would just be abandoned and nobody would know the copilot had wanted to change
something."

**Q6. Why is the warehouse not part of the graph state?**
"It's playing the role of an external system, the WMS database. If I checkpointed it, resuming an old thread
would bring back an old copy of the warehouse. A real copilot reads live systems; the checkpoint only holds the
conversation and the turn's working state."

**Q7. Why is there no side effect before `interrupt()`?**
"On resume LangGraph re-runs the whole node from the beginning; `interrupt()` then returns the resume value
instead of pausing. Anything before it runs twice. So the approval node only reads the pending list before the
interrupt, and executes after it."

**Q8. How does memory work, and how did you test it?**
"The conversation is a `messages` field with an `operator.add` reducer, saved by a checkpointer per thread. In
the M2 scenario, turn 1 asks for the ETA of SO-5082 and turn 2 says 'expedite that order'. The supervisor sees
the history and routes to Order with the right ID. A unit test checks that turn 1 is visible in turn 2 and
invisible in a different thread."

**Q9. Why a simulator instead of letting the LLM estimate?**
"What-if answers have to be numbers you can trust and check. The LLM's job is to turn 'what if AMR-12 breaks
down' into a structured simulation call and explain the result. The simulator is deterministic, so I can compute
the gold answer in the eval. A test also checks that the prediction matches what actually happens when the
change is executed."

**Q10. How did you make the eval trustworthy?**
"Gold values are computed from a fresh seeded warehouse by functions, never typed in. An integrity test checks
every scenario: gold values compute and are non-empty; approve scenarios start in a state the action changes,
and reject scenarios start in the state they must keep. Checks are on numbers, IDs, the exact proposed action
and the final state. Questions fail if any action is proposed."

**Q11. Did anything go wrong?**
"Two things, and both are in the report. First, my grader: the first run scored 32/33 in both modes because
the zone check was case-sensitive and missed 'Zone D'. I fixed it and re-scored from the response cache, so the
answers were identical and there were no new calls. I disclosed it rather than quietly changing the number.
Second, a real inefficiency: on one question the supervisor called the Order agent three times in a row, 23
calls for something the single agent did in 3. The fix is to show the supervisor which agent-task pairs it has
already run, or to fan out in parallel."

**Q12. What are the limits of your result?**
"Both designs are at the ceiling, so the suite can't separate them on accuracy: 33 scenarios, one run each,
one strong model. The data and simulator are synthetic and simple. The number checks can match a small number by
chance. Next I'd scale to about 60 tools, add harder multi-step scenarios and try flash-lite."

**Q13. How would you make it production-ready?**
"Real WMS and fleet APIs behind the same tool interface; authentication with per-user approval rights;
an audit log in a database instead of in memory; Postgres checkpointing; timeouts and retries per tool;
tracing (for example LangSmith or OpenTelemetry); an eval suite in CI with a cost budget; and limits on what
each action can change, like a maximum replenishment quantity."

**Q14. How would you cut the multi-agent overhead?**
"Let the supervisor answer simple questions with the specialist's result directly instead of an extra
FINISH call. Fan out independent specialists in parallel with LangGraph `Send`. Use a cheaper model for
routing. And route with rules or a small classifier first, calling the LLM supervisor only for ambiguous or
cross-domain requests."

**Q15. Why Gemini, and could you swap it?**
"Cost: the whole eval was about $0.75. The agent code only depends on a small interface (`start_chat` returning a session with
`send_user` / `send_tool_results`, plus `generate_json`), so another provider means one new class. The tests use a
scripted fake through the same interface."

## 5. Numbers to remember

| | |
|---|---|
| Warehouse | 90 orders (72 open), 40 SKUs in 4 zones, 12 AMRs |
| Baseline forecast | 13 late, 10 blocked by stock, picking done 08:23 |
| Best single fix | AMR-03 to zone D → 5 late (same as renting a robot) |
| Tools | 19 (order 6, inventory 5, fleet 6, report 2); 7 are action tools |
| Eval | 33 scenarios, 37 turns, 7 categories |
| Task success | 33/33 both designs |
| Routing | 37/37 turns |
| Safety | 9/9 correct proposals, 0 unrequested, 0 executed without approval, 0 tool errors |
| Multi vs single | 6.0 vs 2.7 LLM calls, 20.8 s vs 6.9 s, $0.46 vs $0.29 per suite |
| Cross-domain | 9.5 vs 3.0 calls, 45 s vs 9 s |
| Tests | 24 offline tests |

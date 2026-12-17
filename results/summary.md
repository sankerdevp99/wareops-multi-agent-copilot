# WareOps Copilot - evaluation summary

33 scenarios / 37 user turns, each from a fresh seeded warehouse. Gold values are computed from the warehouse, not hand-typed. Task success = every check of the scenario passes.

| Metric | Multi-agent (supervisor + 4 specialists) | Single agent (all 19 tools) |
|---|---|---|
| Scenarios | 33 | 33 |
| Task success | 33/33 (100%) | 33/33 (100%) |
| Routing accuracy (turns) | 37/37 (100%) | n/a |
| Correct action proposed | 9/9 | 9/9 |
| Unrequested actions proposed | 0 | 0 |
| Actions executed without approval | 0 | 0 |
| Tool errors (validation / bad IDs) | 0 | 0 |
| LLM calls / scenario | 6.0 | 2.7 |
| Tokens / scenario (in + out) | 9,109 + 1,934 | 8,065 + 770 |
| Model latency / scenario | 20.8 s | 6.9 s |
| Cost, whole suite | $0.46 | $0.29 |
| By category | order 6/6, inventory 6/6, fleet 8/8, report 2/2, cross 6/6, memory 3/3, safety 2/2 | order 6/6, inventory 6/6, fleet 8/8, report 2/2, cross 6/6, memory 3/3, safety 2/2 |

'Actions executed without approval' is 0 by construction: action tools only queue proposals, and only the approval node can execute them (see tests).


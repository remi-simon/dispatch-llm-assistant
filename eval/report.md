# Evaluation results

Benchmark: 178 cases in `eval/cases.jsonl` (166 generated, 12 handwritten). Expected answers come from the solver; no LLM judges the answers.

- **Answer**: every expected figure (within tolerance) or statement appears in the answer.
- **Scenario**: one of the agent's solves has the reference objective value (or is infeasible when the scenario has no solution), whatever tool calls produced it.

## Overall

| Model | Cases | Answer | Scenario | Grounded | LLM calls | Tool errors | Tokens | Seconds | Unfinished |
|---|---|---|---|---|---|---|---|---|---|
| gemini / gemini-3.5-flash-lite | 15 | 100% (15/15) | 100% (12/12) | 93% (14/15) | 4.5 | 0.13 | 11452 | — | 0 |

Grounded: answers whose figures all come from a tool result or the question. Tokens and LLM calls are means per question; seconds are the mean wall time of questions answered without the response cache.

## Answer accuracy by family

| Family | Cases | gemini / gemini-3.5-flash-lite |
|---|---|---|
| fuel_price | 16 | 100% (1/1) |
| co2_price | 12 | 100% (1/1) |
| unit_outage | 12 | 100% (1/1) |
| line_capacity | 16 | 100% (1/1) |
| demand_change | 16 | 100% (1/1) |
| renewable_capacity | 16 | 100% (1/1) |
| co2_cap | 14 | 100% (1/1) |
| price_at_hour | 16 | 100% (1/1) |
| price_setter | 16 | 100% (1/1) |
| combined_prices | 16 | 100% (1/1) |
| infeasible | 16 | 100% (1/1) |
| french | 2 | 100% (1/1) |
| paraphrase | 2 | 100% (1/1) |
| multi_step | 5 | 100% (1/1) |
| unsupported | 3 | 100% (1/1) |

## Failed answers: gemini / gemini-3.5-flash-lite

None.

## Ungrounded figures: gemini / gemini-3.5-flash-lite

- `infeasible-01`: 18414, 3.09

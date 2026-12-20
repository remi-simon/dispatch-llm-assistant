# Evaluation results

Benchmark: 178 cases in `eval/cases.jsonl` (166 generated, 12 handwritten). Expected answers come from the solver; no LLM judges the answers.

- **Answer**: every expected figure (within tolerance) or statement appears in the answer.
- **Scenario**: one of the agent's solves has the reference objective value (or is infeasible when the scenario has no solution), whatever tool calls produced it.

## Overall

| Model | Cases | Answer | Scenario | Grounded | LLM calls | Tool errors | Tokens | Seconds | Unfinished |
|---|---|---|---|---|---|---|---|---|---|
| gemini / gemini-3.5-flash-lite | 178 | 99% (177/178) | 100% (141/141) | 92% (164/178) | 4.6 | 0.03 | 12279 | 16.6 | 0 |
| groq / openai/gpt-oss-120b | 35 | 89% (31/35) | 88% (30/34) | 63% (22/35) | 4.8 | 0.20 | 12381 | 36.7 | 0 |
| groq / openai/gpt-oss-20b | 43 | 86% (37/43) | 79% (26/33) | 86% (37/43) | 4.0 | 0.26 | 8942 | 22.4 | 0 |
| groq / qwen/qwen3.8-27b | 30 | 63% (19/30) | 79% (19/24) | 87% (26/30) | 2.9 | 0.00 | 8132 | 61.5 | 11 |

## Same questions (22 cases answered by every model)

The models did not all answer the whole benchmark: this table compares them on the same questions.

| Model | Cases | Answer | Scenario | Grounded | LLM calls | Tool errors | Tokens | Seconds | Unfinished |
|---|---|---|---|---|---|---|---|---|---|
| gemini / gemini-3.5-flash-lite | 22 | 100% (22/22) | 100% (21/21) | 100% (22/22) | 4.9 | 0.00 | 11952 | 21.5 | 0 |
| groq / openai/gpt-oss-120b | 22 | 82% (18/22) | 81% (17/21) | 59% (13/22) | 4.2 | 0.05 | 10307 | 31.2 | 0 |
| groq / openai/gpt-oss-20b | 22 | 73% (16/22) | 67% (14/21) | 91% (20/22) | 4.0 | 0.27 | 9012 | 23.6 | 0 |
| groq / qwen/qwen3.8-27b | 22 | 68% (15/22) | 81% (17/21) | 82% (18/22) | 3.4 | 0.00 | 9343 | 72.4 | 7 |

Grounded: answers whose figures all come from a tool result or the question. Tokens and LLM calls are means per question; seconds are the mean wall time of questions answered without the response cache.

## Answer accuracy by family

| Family | Cases | gemini / gemini-3.5-flash-lite | groq / openai/gpt-oss-120b | groq / openai/gpt-oss-20b | groq / qwen/qwen3.8-27b |
|---|---|---|---|---|---|
| fuel_price | 16 | 100% (16/16) | 100% (16/16) | 100% (3/3) | 67% (2/3) |
| co2_price | 12 | 100% (12/12) | 100% (3/3) | 67% (2/3) | 33% (1/3) |
| unit_outage | 12 | 100% (12/12) | 67% (2/3) | 100% (3/3) | 100% (3/3) |
| line_capacity | 16 | 100% (16/16) | 100% (3/3) | 67% (2/3) | 67% (2/3) |
| demand_change | 16 | 100% (16/16) | 100% (3/3) | 100% (3/3) | 67% (2/3) |
| renewable_capacity | 16 | 100% (16/16) | 100% (3/3) | 67% (2/3) | 33% (1/3) |
| co2_cap | 14 | 100% (14/14) | 0% (0/3) | 0% (0/3) | 100% (3/3) |
| price_at_hour | 16 | 100% (16/16) | 100% (1/1) | 100% (3/3) | 100% (3/3) |
| price_setter | 16 | 100% (16/16) | — | 100% (3/3) | 0% (0/3) |
| combined_prices | 16 | 100% (16/16) | — | 100% (3/3) | 67% (2/3) |
| infeasible | 16 | 94% (15/16) | — | 100% (3/3) | — |
| french | 2 | 100% (2/2) | — | 100% (2/2) | — |
| paraphrase | 2 | 100% (2/2) | — | 100% (2/2) | — |
| multi_step | 5 | 100% (5/5) | — | 100% (3/3) | — |
| unsupported | 3 | 100% (3/3) | — | 100% (3/3) | — |

## Failed answers: gemini / gemini-3.5-flash-lite

- `infeasible-04` (scenario ok) What would the total cost be if 90% of demand had to be met by wind and solar? → missing: states that the scenario is infeasible

## Failed answers: groq / openai/gpt-oss-120b

- `unit_outage-01` (wrong scenario) If only half of the capacity of the CCGT (combined-cycle gas plant) in zone B were available, what would the time-averaged electricity price in zone B be? → missing: mean price in zone B (€/MWh) = 91.2
- `co2_cap-01` (wrong scenario) What implicit CO2 price would a cap of 500 kt on the week's emissions create? → missing: implicit CO2 price (€/t) = 4816.53
- `co2_cap-02` (wrong scenario) What implicit CO2 price would a cap of 580 kt on the week's emissions create? → missing: implicit CO2 price (€/t) = 3399.18
- `co2_cap-03` (wrong scenario) What implicit CO2 price would a cap of 460 kt on the week's emissions create? → missing: implicit CO2 price (€/t) = 5380.89

## Failed answers: groq / openai/gpt-oss-20b

- `co2_price-03` (wrong scenario) If the CO2 price were 0 €/t, how much CO2 would the power system emit over the week? → missing: CO2 emissions (kt) = 954.7
- `line_capacity-01` (wrong scenario) If the interconnection between B and C had a capacity of 4500 MW, in how many hours of the week would it be congested? → missing: congested hours on B-C = 37
- `renewable_capacity-03` (wrong scenario) How much renewable energy would be curtailed over the week if solar capacity in zone B quadrupled? → missing: curtailment (GWh) = 37.4
- `co2_cap-01` (wrong scenario) What implicit CO2 price would a cap of 500 kt on the week's emissions create? → missing: implicit CO2 price (€/t) = 4816.53
- `co2_cap-02` (wrong scenario) What implicit CO2 price would a cap of 580 kt on the week's emissions create? → missing: implicit CO2 price (€/t) = 3399.18
- `co2_cap-03` (wrong scenario) What implicit CO2 price would a cap of 460 kt on the week's emissions create? → missing: implicit CO2 price (€/t) = 5380.89

## Failed answers: groq / qwen/qwen3.8-27b

- `fuel_price-01` (scenario ok) What would the total cost of the week be if the uranium price doubled? → error: 400: Error code: 400 - tool call validation failed: parameters for tool compare_runs did not match schema: errors: [missing properties: 'run_a']
- `co2_price-01` (wrong scenario) If the CO2 price were 10 €/t, how much CO2 would the power system emit over the week? → error: 400: Error code: 400 - tool call validation failed: attempted to call tool 'set preparatory' which was not in request.tools
- `co2_price-02` (scenario ok) If the CO2 price were 20 €/t, how much CO2 would the power system emit over the week? → error: 400: Error code: 400 - tool call validation failed: parameters for tool compare_runs did not match schema: errors: [missing properties: 'run_a']
- `line_capacity-02` (wrong scenario) If the interconnection between A and B had a capacity of 1000 MW, in how many hours of the week would it be congested? → error: 400: Error code: 400 - tool call validation failed: parameters for tool set_parameter did not match schema: errors: [missing properties: 'path']
- `demand_change-02` (wrong scenario) If peak demand in zone A were 15% higher, what would the total cost of the week be? → error: 400: Error code: 400 - tool call validation failed: attempted to call tool 'setppers' which was not in request.tools
- `renewable_capacity-01` (scenario ok) If wind capacity in zone B increased by 50%, what would the week's CO2 emissions be? → error: 400: Error code: 400 - tool call validation failed: parameters for tool compare_runs did not match schema: errors: [missing properties: 'run_a']
- `renewable_capacity-03` (wrong scenario) How much renewable energy would be curtailed over the week if solar capacity in zone B quadrupled? → error: 400: Error code: 400 - tool call validation failed: attempted to call tool 'set_unit' which was not in request.tools
- `price_setter-01` (no scenario) In the base case, which power plant sets the electricity price in zone C on Wednesday at 10 pm? → error: 400: Error code: 400 - tool call validation failed: parameters for tool explain_duals did not match schema: errors: [missing properties: 'run_id']
- `price_setter-02` (no scenario) In the base case, which power plant sets the electricity price in zone A on Saturday at 7 pm? → error: 413: Error code: 413 - Request too large for model `qwen/qwen3.8-27b` service tier `on_demand` on input tokens per minute (ITPM): Limit 7000, Requested 7047, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing
- `price_setter-03` (no scenario) In the base case, which power plant sets the electricity price in zone C on Saturday at 11 pm? → error: 413: Error code: 413 - Request too large for model `qwen/qwen3.8-27b` service tier `on_demand` on input tokens per minute (ITPM): Limit 7000, Requested 7010, please reduce your message size and try again. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing
- `combined_prices-02` (wrong scenario) What would the total cost of the week be with a gas price of 50 €/MWh and a CO2 price of 120 €/t? → error: 400: Error code: 400 - tool call validation failed: parameters for tool set_parameter did not match schema: errors: [missing properties: 'path', 'value', additionalProperties 'parameter' not allowed]

## Ungrounded figures: gemini / gemini-3.5-flash-lite

- `fuel_price-10`: 2.8
- `demand_change-09`: -17.8
- `co2_cap-05`: 241.9
- `co2_cap-07`: 317640
- `combined_prices-10`: 50
- `combined_prices-13`: 71, -62
- `infeasible-01`: 18414, 3.09
- `infeasible-05`: 402
- `infeasible-06`: 500
- `infeasible-07`: 0.8525, 806400
- `infeasible-08`: 806400, 806400, 270
- `infeasible-16`: 246982, 247
- `hw-04-paraphrase`: 880.8
- `hw-08-multi_step`: 34501.8

## Ungrounded figures: groq / openai/gpt-oss-120b

- `fuel_price-06`: 177, 259
- `fuel_price-07`: 57, 84
- `fuel_price-08`: 57
- `fuel_price-14`: 2.6, 71.5
- `co2_price-02`: 0.9
- `unit_outage-02`: 2.94
- `unit_outage-03`: 2.5
- `demand_change-02`: 90
- `demand_change-03`: 1235, 61, 54
- `renewable_capacity-01`: 0.4
- `renewable_capacity-03`: 37
- `co2_cap-02`: 1.4
- `co2_cap-03`: 1.4

## Ungrounded figures: groq / openai/gpt-oss-20b

- `unit_outage-01`: 2.5
- `demand_change-02`: 18.4
- `infeasible-01`: 403, 200
- `infeasible-02`: 0.3
- `infeasible-03`: 907, 907
- `hw-01-french`: 3675

## Ungrounded figures: groq / qwen/qwen3.8-27b

- `unit_outage-01`: 2500, 2500
- `unit_outage-03`: 11672
- `demand_change-01`: 2900
- `renewable_capacity-02`: -4.1

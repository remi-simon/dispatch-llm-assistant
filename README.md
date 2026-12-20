# LLM scenario assistant for a power dispatch model

[![CI](https://github.com/remi-simon/dispatch-llm-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/remi-simon/dispatch-llm-assistant/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy.readthedocs.io/)

An assistant that answers what-if questions ("What if the gas price doubled?", "Why does the price spike at 7 pm?")
by driving an optimisation model, following the [OptiGuide](https://github.com/microsoft/OptiGuide) approach applied
to power systems.

The LLM does not write the model: it drives it through typed tools. Data stays local; the LLM only sees the question,
the model structure and aggregated results.

> **Status: week 3.** The agent answers questions with a free LLM API (Gemini); a 178-question benchmark graded by
> the solver measures it. Results for several models are in progress.

## Quick start

```bash
uv sync
cp .env.example .env        # then set GEMINI_API_KEY (free key from Google AI Studio)
uv run dispatch-assistant ask "What if the gas price doubled?" --show-tools
uv run dispatch-assistant demo   # runs the demo questions and writes examples/demo.md
```

> **Q: Why does the price spike on Tuesday at 7 pm?**
>
> On Tuesday at 7:00 PM (hour 43), the price spikes to **139.6 €/MWh** across all zones (A, B, and C).
>
> **Mechanism:**
> - **Marginal Unit:** The price is set by **`B_ocgt`** (Open Cycle Gas Turbine in zone B), which runs partially at
>   **186.0 MW** (out of its 2000.0 MW capacity) with a marginal cost of **139.6 €/MWh**.
> - **System State:** Lower-cost baseload and mid-merit units (nuclear, CCGT, and coal across all zones) are operating
>   at full capacity to meet high evening demand. Interconnections between the zones are uncongested (flow on A-B is
>   1230.0 MW against 3000 MW capacity, and on B-C is 350.0 MW against 2500 MW capacity), allowing this marginal cost
>   to set a uniform price across the entire system.

Verbatim answer of `gemini-3.5-flash-lite`, after one `explain_duals` call.

More answers, with the tool calls behind them, in [examples/demo.md](examples/demo.md).

## Model

Multi-zone economic dispatch, formulated as a linear program in Pyomo and solved with HiGHS:

- 3 zones (A, B, C) linked by 2 interconnections (A-B, B-C), transport model;
- 168 hours, from Monday 00:00 to Sunday 23:00;
- thermal units (nuclear, CCGT, OCGT, coal) with marginal cost = (fuel + CO2) / efficiency + variable O&M;
- wind and solar with hourly profiles and possible curtailment;
- storage (pumped hydro, batteries) with round-trip losses and a cyclic state of charge over the week;
- unserved energy priced at 3,000 €/MWh.

The dual of each zone's power balance gives its price; the duals of capacity constraints give the scarcity rent of
units and the value of interconnection congestion. The full formulation and the reading of the duals are in
[docs/model.md](docs/model.md).

Base case: 168 M€ over the week, 675 kt of CO2, average prices of 76 / 87 / 100 €/MWh in A / B / C, peaking at
140 €/MWh on Tuesday at 18:00. Solves in about 0.3 s.

## Tools exposed to the LLM

| Tool | Purpose |
|---|---|
| `get_data(path)` | Read the current scenario's parameters (overview, or a dotted path such as `fuel_prices.gas`) |
| `set_parameter(path, value)` | Change an existing numeric parameter |
| `add_constraint(constraint)` | Add a predefined constraint: `co2_cap`, `min_renewable_share`, `max_net_import`, `must_run` |
| `reset()` | Restore the base scenario |
| `solve(description)` | Solve; returns status, cost, emissions, prices, generation, congestion and warnings |
| `compare_runs(run_a, run_b)` | Differences between two runs |
| `explain_duals(run_id, hour)` | Price formation: marginal unit, zone coupling, congestion, storage |

Errors (unknown path, invalid value, infeasible problem) are returned as messages so that the LLM can correct itself.

```python
from dispatch_assistant import Session

s = Session()
s.solve("base")
s.set_parameter("fuel_prices.gas", 70)
s.solve("gas price x2")
s.compare_runs("run_0", "run_1")  # cost +36.8 M€, average prices up by about 40 €/MWh
s.explain_duals("run_0", hour=43)  # Tuesday 19:00: B_ocgt sets the price of all three zones
```

## How the agent works

1. The base case is solved first, as `run_0`.
2. The question goes to the LLM with a system prompt describing the model and the rules: quote only figures returned
   by the tools, explain the mechanism, report unserved energy and infeasibility.
3. The LLM calls tools; their arguments are validated by Pydantic models, which also generate the JSON schemas sent to
   the LLM. Errors go back to the LLM so that it can correct itself.
4. The loop ends when the LLM answers without calling a tool, or after a maximum number of steps.

The LLM client uses the OpenAI-compatible API, so the provider is a setting: Gemini, Groq, Mistral or a local Ollama
model (`LLM_PROVIDER`, `LLM_MODEL`). Responses are cached on disk by request, and rate limits are retried with
waits suited to per-minute quotas; an exhausted daily quota stops the run with a clear message.

On the Gemini free tier, quotas are set per model and per day, and some models allow only 20 requests a day. The
default, `gemini-3.5-flash-lite`, is fast and has been enough for the demo; a question takes 2 to 6 LLM calls.

## API and demo page

`dispatch-assistant serve` runs an HTTP API (FastAPI) and a one-page demo at <http://localhost:8000>: type a question,
or pick an example, and read the answer with the tool calls and the solves behind it.

![Demo page: the answer to "What if the gas price doubled?", the four tool calls and the two solves behind it](docs/demo.png)

*A live answer from `gemini-3.5-flash-lite`: the agent reads the gas price, doubles it, solves and compares the runs;
the figures match the solver's reference (204.81 M€, +280.1 kt of CO2).*

```bash
uv sync --extra api
uv run dispatch-assistant serve                     # or: --provider groq --model openai/gpt-oss-120b
```

| Endpoint | Purpose |
|---|---|
| `POST /api/ask` | `{"question": "..."}` → Markdown answer, tool calls with their results, solves, LLM calls, tokens, time |
| `GET /api/scenario` | Parameters of the base scenario |
| `GET /api/info` | Version, configured provider and model, example questions |
| `GET /health` | Liveness check |
| `GET /docs` | OpenAPI documentation |

Each question runs on a fresh copy of the base scenario, and questions are served one at a time. Provider errors map
to HTTP statuses: 503 when no LLM is configured, 429 when the daily quota is exhausted, 502 for a refused key or
another provider error. There is no authentication: every question spends the provider's quota, so run it locally or
behind an access control.

### Docker

```bash
docker build -t dispatch-assistant .
docker run --rm -p 8000:8000 --env-file .env dispatch-assistant
```

The image (about 280 MB) runs as a non-root user, with a health check; `.env` is passed at run time and kept out of the
image by `.dockerignore`. The CI builds it, solves the base case in it and checks the endpoints.

## Evaluation

A benchmark of 178 questions whose expected answers are computed by the solver, graded without any LLM judge.

**Cases** (`eval/cases.jsonl`, regenerated with `dispatch-assistant benchmark`):

- 166 generated from question templates and parameter grids, in 11 families: fuel prices, CO2 price, unit outages,
  line capacities, demand changes, renewable capacities, CO2 caps and their implicit price, prices at a given hour,
  price-setting units, combined price changes and infeasible scenarios;
- 12 handwritten: French questions, paraphrases, multi-step scenarios and questions outside the model (a new plant,
  unit commitment, a zone that does not exist).

Each case stores the scenario changes that answer it, as tool calls, and the solver's results for that scenario. A
generated draw is kept only if every checked figure differs from its base case value by more than the tolerance, so
that quoting the base case cannot pass.

**Metrics** (`dispatch-assistant report`, written to `eval/report.md`):

| Metric | Verified by |
|---|---|
| Answer | Every expected figure appears in the answer, within 0.5% or the tools' rounding; or the expected statement (price-setting unit, infeasibility, out of scope) |
| Scenario | One of the agent's solves has the reference objective value, or is infeasible when it should be: any formulation of the same change is accepted |
| Grounded | Every figure of the answer comes from a tool result, the question or the system prompt |
| Cost | LLM calls, tool errors, tokens and wall time per question |

```bash
uv run dispatch-assistant eval --per-family 2          # a balanced subset: 2 cases per family
uv run dispatch-assistant --provider groq eval         # the whole benchmark, with another provider
uv run dispatch-assistant report                       # grade every file of eval/results/
```

Results are written to `eval/results/<provider>--<model>.jsonl` as each case is answered, so a run stopped by a daily
quota resumes where it stopped. Records keep the raw answers, tool calls and solves, and grading happens in the report:
a change to the grader re-grades past runs without calling the LLM again. The CI never calls an LLM: the benchmark,
the grader and the runner are tested offline with a scripted client.

### Results

Run on free tiers in December 2026; full report in [eval/report.md](eval/report.md).

| Model | Cases | Answer | Scenario | Grounded | LLM calls | Tokens |
|---|---|---|---|---|---|---|
| Gemini `gemini-3.5-flash-lite` | 178 (all) | 99% (177/178) | 100% (141/141) | 92% | 4.6 | 12.3k |
| Groq `openai/gpt-oss-120b` | 35 | 89% (31/35) | 88% (30/34) | 63% | 4.8 | 12.4k |
| Groq `openai/gpt-oss-20b` | 43 (subset) | 86% (37/43) | 79% (26/33) | 86% | 4.0 | 8.9k |
| Groq `qwen/qwen3.8-27b` | 30 | 63% (19/30) | 79% (19/24) | 87% | 2.9 | 8.1k |

On the 22 questions every model answered, answer accuracy is 100%, 82%, 73% and 68% in the same order.

- **Gemini Flash-Lite drives the tools almost perfectly**: its only miss is an infeasible scenario it solved but did
  not call infeasible.
- **Both `gpt-oss` models fail every CO2 cap question** (0/3 each) on a unit: asked for a cap of 500 kt, they pass
  `max_tonnes: 500` and report the dual value of a cap a thousand times tighter. Gemini converts correctly.
- **`gpt-oss-120b` is the least grounded** (63%): it adds differences and ratios it computes itself from the tool
  results, which the grader cannot trace to a tool.
- **Qwen's misses are almost all rejected requests** (11 of 30): Groq checks tool calls against their schema and
  rejects calls with missing arguments or invented tool names (9 cases), and 2 conversations grew past the free
  tier's 7,000 input tokens per minute. The agent never sees these errors, so it cannot correct the call.

### Limits of the evaluation

- **Figures, not reasoning.** The grader checks the expected figures, the scenario and the grounding of the figures,
  not the explanation around them. An answer can quote the right cost and still misread the mechanism: in a manual
  check, `gpt-oss-120b` described a net storage charge as a net discharge and inverted the direction of the flows.
- **Lenient phrase checks.** Infeasibility and out-of-scope answers are recognised by phrases ("infeasible", "cannot",
  …): a hedged answer that contains them passes. This concerns 19 cases (16 infeasible, 3 out of scope); the 16
  price-setter cases check the unit's name, which is stricter.
- **One model, synthetic data.** The questions all concern the same 3-zone test case; the scores say how well a model
  drives this tool set, not how it would do on another model or on real data.
- **Free-tier quotas.** The Groq models were evaluated on a balanced subset (3 cases per family), and the daily token
  quotas stopped `gpt-oss-120b` and Qwen before the end of it (35 and 30 of 43 cases); the report compares every model
  on the 22 questions they all answered. With 22 to 43 cases, a difference of 10 points between two models is within
  the noise.
- **Rejected requests count as failures.** A request the provider refuses (malformed tool call, conversation too
  large for the free tier) fails its case: this measures the model on this provider and tier, not the model alone.

## Development

```bash
uv sync --all-extras    # the tests cover the API
uv run pre-commit install   # ruff, mypy and file checks on every commit
uv run pytest
uv run mypy
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)

## Roadmap

- [x] Week 1: dispatch model, data, tools in plain Python
- [x] Week 2: agent loop with tool use, on 5 demo questions
- [x] Week 3: benchmark with solver-computed answers, solver-verified grading, comparison of models on free tiers
- [x] Week 4: FastAPI service, demo page, Docker

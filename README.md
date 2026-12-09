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

> **Status: week 1.** Dispatch model, data and tools in plain Python, no LLM yet.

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

## Development

```bash
uv sync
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
- [ ] Week 2: agent loop with tool use, on 5 demo questions
- [ ] Week 3: evaluation set (~50 questions with computed answers) and metrics
- [ ] Week 4: FastAPI service, Docker, demo, measured results

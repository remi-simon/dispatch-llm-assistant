# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2026-12-20

Fourth milestone: an HTTP API, a demo page and a Docker image.

### Added

- HTTP API (FastAPI, optional `api` extra): `POST /api/ask` returns the answer with its tool calls and solves,
  plus `/api/scenario`, `/api/info` and `/health`. Provider errors map to 503, 429 and 502.
- One-page demo at `/`, without external dependencies: example questions, rendered answer, tool calls with their
  results, solves.
- `dispatch-assistant serve`.
- Dockerfile (multi-stage, non-root, health check) and a CI job that builds the image and checks the endpoints.
- Screenshot of the demo page in the README, on a live `gemini-3.5-flash-lite` answer.

## [0.3.0] - 2026-12-20

Third milestone: a solver-graded benchmark and a comparison of four models on free tiers.

### Added

- Infeasible demo question (must-run coal plant under a CO2 cap it cannot meet), to show how the agent handles a
  scenario without solution.
- Benchmark of 178 questions with expected answers computed by the solver (`eval/cases.jsonl`): 166 generated from
  templates and parameter grids in 11 families, 12 handwritten (French, paraphrases, multi-step, out of scope).
  Generated draws are kept only when the checked figures differ from the base case.
- Grading without an LLM judge: expected figures found in the answer within tolerance (English and French number
  formats), scenario verified by the objective value of the agent's solves, and figures not returned by any tool.
- `dispatch-assistant benchmark`, `eval` (resumable, one results file per model) and `report` (Markdown metrics by
  model and by family, failed answers, ungrounded figures).
- Results of Gemini `gemini-3.5-flash-lite` (whole benchmark) and Groq `gpt-oss-120b`, `gpt-oss-20b` and
  `qwen3.8-27b` (subset of 3 cases per family) in `eval/report.md`, summarised in the README with the limits of the
  evaluation.
- The report compares the models on the questions they all answered.

### Fixed

- A request the provider rejects (400, or 413 when a conversation exceeds the free tier's tokens per minute) fails its
  case instead of stopping the run; the account identifier in provider error messages is not recorded.
- Cached responses carrying a service tier unknown to the SDK are read.

## [0.2.0] - 2026-12-09

Second milestone: an LLM agent answers questions by calling the dispatch tools.

### Added

- Agent loop with tool use: the LLM calls the tools, gets their results or error messages back, and answers once it
  has the figures it needs, within a maximum number of steps.
- System prompt describing the model, the hour numbering and the answering rules.
- Pydantic models of the tool arguments, which validate the LLM's calls and generate the JSON schemas sent to it.
- Provider-agnostic LLM client through the OpenAI-compatible API, with presets for Gemini, Groq, Mistral and Ollama,
  an on-disk response cache, waits on per-minute rate limits and a clear error when the daily quota is exhausted.
- `dispatch-assistant` command line: `ask` for one question, `demo` for the five demo questions.
- Demo transcript in `examples/demo.md`, and `.env.example`.
- Solve summaries split the total cost into generation cost and unserved energy cost.

### Changed

- `Session.call` validates arguments with the Pydantic models instead of inspecting method signatures.

## [0.1.0] - 2026-12-09

First milestone: the dispatch model and the tools the LLM will call, in plain Python, without an LLM yet.

### Added

- Multi-zone economic dispatch LP in Pyomo, solved with HiGHS: 3 zones, 168 hours, thermal units, wind and solar,
  storage and interconnections, with unserved energy priced at the value of lost load.
- Deterministic base case with synthetic demand, wind and solar profiles.
- Tools for the LLM: `get_data`, `set_parameter`, `add_constraint`, `reset`, `solve`, `compare_runs` and
  `explain_duals`. They return aggregated JSON results and explain prices through the duals: marginal unit, zone
  coupling, congestion and storage.
- Predefined additional constraints: `co2_cap`, `min_renewable_share`, `max_net_import` and `must_run`, each with its
  shadow price.
- Warnings in the solve summary when demand is not fully served.
- Model formulation and interpretation of the duals in `docs/model.md`.
- Tests, strict mypy, ruff, pre-commit hooks and GitHub Actions CI.
- MIT license.

[Unreleased]: https://github.com/remi-simon/dispatch-llm-assistant/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/remi-simon/dispatch-llm-assistant/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/remi-simon/dispatch-llm-assistant/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/remi-simon/dispatch-llm-assistant/releases/tag/v0.2.0
[0.1.0]: https://github.com/remi-simon/dispatch-llm-assistant/releases/tag/v0.1.0

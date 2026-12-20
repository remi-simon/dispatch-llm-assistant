"""Run the benchmark with an LLM and report the metrics.

Results go to one JSONL file per model, one record per case, written as soon as the case is
answered: an interrupted run (daily quota, network error) resumes where it stopped. Records keep
the raw answer, the tool calls and the agent's solves, and grading happens in the report, so an
improved grader re-grades past runs without spending quota again.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import APIStatusError

from .agent import Agent
from .benchmark import Case
from .grading import Grade, grade
from .llm import LLMClient
from .tools import Session

DEFAULT_RESULTS = Path("eval/results")
DEFAULT_REPORT = Path("eval/report.md")
REJECTED_REQUESTS = (400, 413)
# Provider error messages name the account (e.g. "in organization `org_...`"): kept out of the results.
_ACCOUNT_ID = re.compile(r" in organization `[^`]*`")


def results_path(provider: str, model: str, directory: Path = DEFAULT_RESULTS) -> Path:
    return directory / f"{provider}--{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.jsonl"


def select(
    cases: list[Case],
    families: Iterable[str] | None = None,
    split: str | None = None,
    per_family: int | None = None,
    limit: int | None = None,
) -> list[Case]:
    """Subset of the benchmark: by family, by split, the first N of each family, the first N overall."""
    wanted = set(families or [])
    chosen = [c for c in cases if (not wanted or c.family in wanted) and (split is None or c.split == split)]
    if per_family is not None:
        count: dict[str, int] = defaultdict(int)
        kept = []
        for c in chosen:
            count[c.family] += 1
            if count[c.family] <= per_family:
                kept.append(c)
        chosen = kept
    return chosen[:limit] if limit is not None else chosen


def load_records(path: Path) -> dict[str, dict[str, Any]]:
    """Records of a results file by case id; a later record of a case replaces an earlier one."""
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["case_id"]: r for r in records}


def run_case(agent: Agent, case: Case) -> dict[str, Any]:
    """Answer one case and return its record (without grading)."""
    client = agent.client
    cache_hits = client.usage.cache_hits if isinstance(client, LLMClient) else 0
    session = Session()
    record: dict[str, Any] = {"case_id": case.id, "question": case.question}
    if isinstance(client, LLMClient):
        record |= {"provider": client.config.provider, "model": client.config.model}
    try:
        result = agent.ask(case.question, session)
    except APIStatusError as exc:
        # The provider rejected one request of this question: a malformed tool call (400), or a conversation
        # grown past what the account may send at once (413). A failed case, not a reason to stop the run.
        if exc.status_code not in REJECTED_REQUESTS:
            raise
        return record | {
            "answer": "",
            "stopped": "error",
            "error": _ACCOUNT_ID.sub("", f"{exc.status_code}: {exc.message}")[:500],
            "tool_calls": [],
            "llm_calls": 0,
            "cached_llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "seconds": 0.0,
            "runs": _runs(session),
        }
    record |= {
        "answer": result.answer,
        "stopped": result.stopped,
        "tool_calls": [
            {"name": c.name, "arguments": c.arguments, "error": c.error, "result": c.result} for c in result.tool_calls
        ],
        "llm_calls": result.llm_calls,
        "cached_llm_calls": (client.usage.cache_hits - cache_hits) if isinstance(client, LLMClient) else 0,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "seconds": round(result.seconds, 2),
        "runs": _runs(session),
    }
    return record


def _runs(session: Session) -> list[dict[str, Any]]:
    return [
        {
            "id": run_id,
            "description": session.run_descriptions[run_id],
            "status": run.status,
            "total_cost_meur": run.total_cost / 1e6 if run.optimal else None,
        }
        for run_id, run in session.runs.items()
    ]


def run(
    agent: Agent,
    cases: list[Case],
    output: Path,
    progress: Callable[[Case, dict[str, Any], Grade], None] | None = None,
) -> int:
    """Answer the cases that have no record in ``output`` yet; return how many were answered.

    A request rejected as invalid (400) fails its case only. Other provider errors propagate, after
    the finished cases are saved, so that a quota exhaustion stops the run instead of recording a
    series of failures.
    """
    done = load_records(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    answered = 0
    for case in cases:
        if case.id in done:
            continue
        record = run_case(agent, case)
        with output.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        answered += 1
        if progress:
            progress(case, record, grade(case, record))
    return answered


# ------------------------------------------------------------------------ report


@dataclass
class ModelResults:
    label: str
    graded: list[tuple[Case, dict[str, Any], Grade]]


def _pct(ok: int, n: int) -> str:
    return f"{100 * ok / n:.0f}% ({ok}/{n})" if n else "—"


def _answer_rate(items: list[tuple[Case, dict[str, Any], Grade]]) -> str:
    return _pct(sum(g.answer_ok for _, _, g in items), len(items))


def _scenario_rate(items: list[tuple[Case, dict[str, Any], Grade]]) -> str:
    scored = [g.scenario_ok for _, _, g in items if g.scenario_ok is not None]
    return _pct(sum(scored), len(scored))


def _mean(values: list[float], digits: int = 1) -> str:
    return f"{statistics.fmean(values):.{digits}f}" if values else "—"


def load_results(paths: list[Path], cases: list[Case]) -> list[ModelResults]:
    by_id = {c.id: c for c in cases}
    results = []
    for path in paths:
        records = [r for r in load_records(path).values() if r["case_id"] in by_id]
        if not records:
            continue
        first = records[0]
        label = f"{first.get('provider', '?')} / {first.get('model', path.stem)}"
        graded = [(by_id[r["case_id"]], r, grade(by_id[r["case_id"]], r)) for r in records]
        graded.sort(key=lambda g: list(by_id).index(g[0].id))
        results.append(ModelResults(label, graded))
    return results


def _overall_table(results: list[ModelResults]) -> list[str]:
    lines = [
        "| Model | Cases | Answer | Scenario | Grounded | LLM calls | Tool errors | Tokens | Seconds | Unfinished |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in results:
        records = [r for _, r, _ in m.graded]
        live = [r for r in records if r.get("cached_llm_calls", 0) == 0]
        cells = [
            m.label,
            str(len(m.graded)),
            _answer_rate(m.graded),
            _scenario_rate(m.graded),
            _pct(sum(not g.ungrounded for _, _, g in m.graded), len(m.graded)),
            _mean([r["llm_calls"] for r in records]),
            _mean([sum(c["error"] for c in r["tool_calls"]) for r in records], 2),
            _mean([r["prompt_tokens"] + r["completion_tokens"] for r in records], 0),
            _mean([r["seconds"] for r in live]),
            str(sum(r.get("stopped") != "answer" or bool(r.get("error")) for r in records)),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def report(results: list[ModelResults], cases: list[Case]) -> str:
    """Markdown report: overall metrics, accuracy by family, and the failed cases of each model."""
    lines = ["# Evaluation results", ""]
    if not results:
        return "\n".join([*lines, "No results yet: run `dispatch-assistant eval` first.", ""])
    lines += [
        f"Benchmark: {len(cases)} cases in `eval/cases.jsonl` "
        f"({sum(c.split == 'generated' for c in cases)} generated, {sum(c.split == 'handwritten' for c in cases)} "
        "handwritten). Expected answers come from the solver; no LLM judges the answers.",
        "",
        "- **Answer**: every expected figure (within tolerance) or statement appears in the answer.",
        "- **Scenario**: one of the agent's solves has the reference objective value (or is infeasible when the "
        "scenario has no solution), whatever tool calls produced it.",
        "",
        "## Overall",
        "",
        *_overall_table(results),
    ]
    common = set.intersection(*({c.id for c, _, _ in m.graded} for m in results))
    if len(results) > 1 and any(len(m.graded) != len(common) for m in results):
        same = [ModelResults(m.label, [g for g in m.graded if g[0].id in common]) for m in results]
        lines += [
            "",
            f"## Same questions ({len(common)} cases answered by every model)",
            "",
            "The models did not all answer the whole benchmark: this table compares them on the same questions.",
            "",
            *_overall_table(same),
        ]
    lines += [
        "",
        "Grounded: answers whose figures all come from a tool result or the question. "
        "Tokens and LLM calls are means per question; seconds are the mean wall time of questions answered without "
        "the response cache.",
        "",
        "## Answer accuracy by family",
        "",
        "| Family | Cases | " + " | ".join(m.label for m in results) + " |",
        "|---|---|" + "---|" * len(results),
    ]
    families = list(dict.fromkeys(c.family for c in cases))
    for family in families:
        n = sum(c.family == family for c in cases)
        cells = [_answer_rate([g for g in m.graded if g[0].family == family]) for m in results]
        lines.append(f"| {family} | {n} | " + " | ".join(cells) + " |")
    for m in results:
        failed = [(c, r, g) for c, r, g in m.graded if not g.answer_ok]
        lines += ["", f"## Failed answers: {m.label}", ""]
        if not failed:
            lines.append("None.")
            continue
        for c, _, g in failed:
            scenario = {True: "scenario ok", False: "wrong scenario", None: "no scenario"}[g.scenario_ok]
            lines.append(f"- `{c.id}` ({scenario}) {c.question} → {g.failure}")
    for m in results:
        flagged = [(c, g) for c, _, g in m.graded if g.ungrounded]
        lines += ["", f"## Ungrounded figures: {m.label}", ""]
        if not flagged:
            lines.append("None.")
        for c, g in flagged:
            lines.append(f"- `{c.id}`: " + ", ".join(f"{x:g}" for x in g.ungrounded))
    return "\n".join(lines) + "\n"

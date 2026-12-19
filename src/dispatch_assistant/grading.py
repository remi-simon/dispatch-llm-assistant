"""Grading of the agent's answers against the solver's reference results.

Two independent verdicts per case, with no LLM judge:

- **answer**: every check passes. A numeric check passes when some number in the answer is
  within tolerance of the reference figure; a text check when the answer contains the expected
  phrases (used for price setters, infeasibility and questions outside the model).
- **grounding**: the figures of the answer that no tool returned and the question does not
  contain. The system prompt forbids them; derived figures (a percentage change computed by the
  LLM) count as ungrounded too, so this measures compliance with the prompt, not only errors.
- **scenario**: the agent built the right scenario, i.e. one of its solves has the reference
  objective value (or, for an infeasible case, one of its solves is infeasible). The solver
  is the verifier: any formulation of the same change that yields the same optimum is accepted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .agent import SYSTEM_PROMPT
from .benchmark import Case, Check, tolerance
from .data import HOURS

# A digit run with single separators inside: "1,175.7", "204,81", "16 000", "-3.5".
_NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:[ \u00a0\u202f,.]\d+)*")
_SPACES = " \u00a0\u202f"


def _parse(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _readings(token: str) -> set[float]:
    """Every plausible value of a number token, in English or French notation."""
    sign = -1.0 if token[0] in "-−" else 1.0
    token = token.lstrip("-−")
    values: set[float] = set()
    compact = "".join(c for c in token if c not in _SPACES)
    for candidate in (
        compact.replace(",", ""),  # English: "1,175.7"
        compact.replace(".", "").replace(",", "."),  # French: "1.175,7" or "204,81"
        compact.replace(",", "."),  # decimal comma without thousands
    ):
        value = _parse(candidate)
        if value is not None:
            values.add(sign * value)
    # Space-separated pieces may be distinct numbers ("hour 42 140"), and so may comma-separated ones.
    for part in re.split(f"[{_SPACES}]", token):
        for piece in (part, *part.split(",")):
            value = _parse(piece.replace(",", "")) if piece else None
            if value is not None:
                values.add(value)
    return values


def numbers(answer: str) -> set[float]:
    """All numbers found in an answer, with every plausible reading of each."""
    found: set[float] = set()
    for match in _NUMBER.finditer(answer):
        found |= _readings(match.group())
    return found


def _normalize(text: str) -> str:
    return text.lower().replace("\u2019", "'").replace("\u00a0", " ").replace("\u202f", " ")


def check_passes(check: Check, answer: str, found: set[float] | None = None) -> bool:
    if check.value is not None:
        found = numbers(answer) if found is None else found
        tol = tolerance(check)
        # Compare magnitudes: "a decrease of 5" and "-5" both state a change of -5.
        return any(abs(abs(x) - abs(check.value)) <= tol for x in found)
    text = _normalize(answer)
    return any(all(phrase in text for phrase in group) for group in check.phrases)


def _close(x: float, y: float) -> bool:
    return abs(abs(x) - abs(y)) <= max(0.011, 0.005 * abs(y))


def ungrounded(record: dict[str, Any]) -> list[float]:
    """Figures of the answer found neither in the tool results nor in the question.

    The system prompt's figures count as known (e.g. the 168 hours of the week). Small integers
    (hours of the day, days, counts of zones) are ignored: they are too common to
    tell anything, and the tools give hours as labels that the answer may rephrase.
    """
    sources = numbers(record.get("question", "")) | numbers(SYSTEM_PROMPT) | {float(HOURS)}
    for call in record.get("tool_calls", []):
        sources |= numbers(json.dumps(call.get("arguments"), ensure_ascii=False))
        sources |= numbers(json.dumps(call.get("result"), ensure_ascii=False))
    answer = record.get("answer", "")
    out = []
    for match in _NUMBER.finditer(answer):
        readings = _readings(match.group())
        if all(x == int(x) and abs(x) <= 31 for x in readings):
            continue
        if re.search(r"(hour|heure)s?\s*$", answer[: match.start()], re.IGNORECASE):
            continue  # hour index, converted from a time with the formula of the system prompt
        if not any(_close(x, y) for x in readings for y in sources):
            out.append(_display(match.group(), readings))
    return out


def _display(token: str, readings: set[float]) -> float:
    """The English reading of a token when it has one, for the report."""
    english = _parse("".join(c for c in token if c not in _SPACES).replace(",", "").replace("−", "-"))
    return english if english is not None else max(readings, key=abs)


@dataclass
class Grade:
    answer_ok: bool
    scenario_ok: bool | None  # None when the case needs no scenario change
    checks: list[bool] = field(default_factory=list)
    failure: str = ""  # why the answer fails, for the report
    ungrounded: list[float] = field(default_factory=list)  # figures not returned by any tool


def scenario_matches(case: Case, runs: list[dict[str, Any]]) -> bool | None:
    """Whether one of the agent's solves reproduces the reference scenario."""
    if case.expected_status == "infeasible":
        return any(r["status"] == "infeasible" for r in runs)
    if case.expected_status != "optimal" or case.reference_cost_meur is None:
        return None
    ref = case.reference_cost_meur
    return any(
        r["status"] == "optimal"
        and r["id"] != "run_0"
        and r["total_cost_meur"] is not None
        and abs(r["total_cost_meur"] - ref) <= max(1e-4 * abs(ref), 1e-3)
        for r in runs
    )


def grade(case: Case, record: dict[str, Any]) -> Grade:
    """Grade one evaluation record (see evaluation.run_case) against its case."""
    scenario_ok = scenario_matches(case, record.get("runs", []))
    if record.get("error"):
        return Grade(False, scenario_ok, failure=f"error: {record['error']}")
    if record.get("stopped") != "answer":
        return Grade(False, scenario_ok, failure="stopped before answering")
    answer = record.get("answer", "")
    found = numbers(answer)
    results = [check_passes(c, answer, found) for c in case.checks]
    failed = [c.label for c, ok in zip(case.checks, results, strict=True) if not ok]
    failure = ""
    if failed:
        failure = "missing: " + ", ".join(
            f"{c.label} = {c.value:g}" if c.value is not None else c.label for c in case.checks if c.label in failed
        )
    return Grade(all(results), scenario_ok, results, failure, ungrounded(record))

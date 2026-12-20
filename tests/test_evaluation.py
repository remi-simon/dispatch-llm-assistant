"""Evaluation runner and report, with a scripted LLM: no network call, no quota used."""

import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
from openai import APIStatusError, BadRequestError
from openai.types.chat import ChatCompletion

from dispatch_assistant.agent import Agent
from dispatch_assistant.benchmark import Case, Op, number_check
from dispatch_assistant.evaluation import (
    ModelResults,
    load_records,
    load_results,
    report,
    results_path,
    run,
    select,
)
from dispatch_assistant.grading import Grade, grade


def _completion(content: str | None = None, calls: list[tuple[str, dict[str, Any]]] | None = None) -> ChatCompletion:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for i, (name, args) in enumerate(calls)
        ]
    return ChatCompletion.model_validate(
        {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
    )


class ScriptedClient:
    def __init__(self, responses: list[ChatCompletion | Exception]):
        self.responses = list(responses)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletion:
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


GAS_X2 = Case(
    id="gas-x2",
    split="generated",
    family="fuel_price",
    question="What would the total cost of the week be if the gas price doubled?",
    ops=[Op(tool="set_parameter", args={"path": "fuel_prices.gas", "value": 70.0})],
    expected_status="optimal",
    reference_cost_meur=204.8116,
    checks=[number_check("total cost (M€)", 204.81, 2)],
)
BASE = Case(
    id="base",
    split="handwritten",
    family="multi_step",
    question="What is the total cost of the base case?",
    expected_status="base",
    checks=[number_check("total cost (M€)", 168.06, 2)],
)


def test_select() -> None:
    cases = [GAS_X2, BASE]
    assert select(cases, families=["fuel_price"]) == [GAS_X2]
    assert select(cases, split="handwritten") == [BASE]
    assert select(cases, per_family=1, limit=1) == [GAS_X2]


def test_results_path_is_a_safe_file_name() -> None:
    assert results_path("groq", "openai/gpt-oss-120b", Path("r")) == Path("r/groq--openai_gpt-oss-120b.jsonl")


def test_run_records_resumes_and_reports(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    client = ScriptedClient(
        [
            _completion(calls=[("set_parameter", {"path": "fuel_prices.gas", "value": 70})]),
            _completion(calls=[("solve", {"description": "gas x2"})]),
            _completion("The total cost rises to 204.81 M€."),
            _completion("The base case costs 170 M€."),  # wrong figure
        ]
    )
    agent = Agent(client)
    assert run(agent, [GAS_X2, BASE], output) == 2
    records = load_records(output)
    assert set(records) == {"gas-x2", "base"}
    assert [r["id"] for r in records["gas-x2"]["runs"]] == ["run_0", "run_1"]

    # Resume: the finished cases are skipped, so the client is not called again.
    assert run(agent, [GAS_X2, BASE], output) == 0

    results = load_results([output], [GAS_X2, BASE])
    grades = {c.id: g for c, _, g in results[0].graded}
    assert grades["gas-x2"].answer_ok and grades["gas-x2"].scenario_ok
    assert not grades["base"].answer_ok and grades["base"].scenario_ok is None

    text = report(results, [GAS_X2, BASE])
    assert "| 50% (1/2) | 100% (1/1) |" in text
    assert "`base`" in text and "168.06" in text


def test_a_rejected_request_fails_its_case_only(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    response = httpx.Response(400, text="tool_use_failed", request=httpx.Request("POST", "http://localhost"))
    client = ScriptedClient(
        [
            BadRequestError("Failed to call a function", response=response, body=None),
            _completion("The base case costs 168.06 M€."),
        ]
    )
    assert run(Agent(client), [GAS_X2, BASE], output) == 2
    records = load_records(output)
    assert records["gas-x2"]["stopped"] == "error" and "400" in records["gas-x2"]["error"]
    grades = {c.id: g for c, _, g in load_results([output], [GAS_X2, BASE])[0].graded}
    assert not grades["gas-x2"].answer_ok and grades["base"].answer_ok


def test_a_request_too_large_fails_its_case_only(tmp_path: Path) -> None:
    output = tmp_path / "results.jsonl"
    response = httpx.Response(413, text="Request too large", request=httpx.Request("POST", "http://localhost"))
    client = ScriptedClient(
        [
            APIStatusError(
                "Request too large for model `m` in organization `org_123` on tokens", response=response, body=None
            ),
            _completion("The base case costs 168.06 M€."),
        ]
    )
    assert run(Agent(client), [GAS_X2, BASE], output) == 2
    records = load_records(output)
    assert records["gas-x2"]["stopped"] == "error" and "413" in records["gas-x2"]["error"]
    assert records["base"]["stopped"] == "answer"
    assert "org_123" not in records["gas-x2"]["error"]


def test_report_compares_models_on_the_same_questions() -> None:
    def record(case: Case, answer: str) -> dict[str, Any]:
        return {"case_id": case.id, "question": case.question, "answer": answer, "stopped": "answer", "runs": []}

    def graded(*items: tuple[Case, str]) -> list[tuple[Case, dict[str, Any], Grade]]:
        return [(c, record(c, a), grade(c, record(c, a))) for c, a in items]

    for r in (full := graded((GAS_X2, "204.81 M€"), (BASE, "168.06 M€"))):
        r[1].update(tool_calls=[], llm_calls=1, prompt_tokens=1, completion_tokens=1, seconds=1.0)
    partial = graded((BASE, "170 M€"))
    partial[0][1].update(tool_calls=[], llm_calls=1, prompt_tokens=1, completion_tokens=1, seconds=1.0)
    text = report([ModelResults("full", full), ModelResults("partial", partial)], [GAS_X2, BASE])
    same = text.split("## Same questions (1 cases answered by every model)")[1]
    assert "| full | 1 | 100% (1/1) |" in same and "| partial | 1 | 0% (0/1) |" in same

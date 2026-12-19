"""Agent loop and LLM client tests, with a scripted client: no network call, no quota used."""

import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from openai import APIStatusError, RateLimitError
from openai.types.chat import ChatCompletion

from dispatch_assistant.agent import Agent
from dispatch_assistant.llm import LLMClient, LLMConfig, ProviderAccessError, QuotaExhaustedError
from dispatch_assistant.schemas import TOOLS, tool_specs
from dispatch_assistant.tools import Session


def completion(content: str | None = None, calls: list[tuple[str, Any]] | None = None) -> ChatCompletion:
    tool_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)},
        }
        for i, (name, args) in enumerate(calls or [])
    ]
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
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
    """Returns the scripted responses in order and records the messages it receives."""

    def __init__(self, responses: list[ChatCompletion]):
        self.responses = list(responses)
        self.received: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletion:
        self.received.append([dict(m) for m in messages])
        return self.responses.pop(0)


def test_agent_runs_tools_and_returns_the_answer() -> None:
    client = ScriptedClient(
        [
            completion(calls=[("set_parameter", {"path": "fuel_prices.gas", "value": 70})]),
            completion(calls=[("solve", {"description": "gas x2"})]),
            completion(calls=[("compare_runs", {"run_a": "run_0", "run_b": "run_1"})]),
            completion("Costs rise."),
        ]
    )
    result = Agent(client).ask("What if the gas price doubled?")

    assert result.answer == "Costs rise."
    assert [c.name for c in result.tool_calls] == ["set_parameter", "solve", "compare_runs"]
    assert result.tool_errors == 0
    assert result.llm_calls == 4
    assert result.prompt_tokens == 400
    # The comparison really ran: its result went back to the LLM.
    last_tool_message = client.received[-1][-1]
    assert last_tool_message["role"] == "tool"
    assert json.loads(last_tool_message["content"])["total_cost_meur"]["delta"] > 0


def test_tool_errors_go_back_to_the_llm() -> None:
    client = ScriptedClient(
        [
            completion(calls=[("set_parameter", {"path": "fuel_prices.oil", "value": 3})]),
            completion(calls=[("set_parameter", "{not json")]),
            completion("Sorry."),
        ]
    )
    result = Agent(client).ask("?")

    assert result.tool_errors == 2
    errors = [json.loads(m["content"])["error"] for m in client.received[-1] if m["role"] == "tool"]
    assert "Unknown path" in errors[0]
    assert "not valid JSON" in errors[1]


def test_agent_stops_after_max_steps() -> None:
    client = ScriptedClient([completion(calls=[("get_data", {})]) for _ in range(3)])
    result = Agent(client, max_steps=3).ask("?")
    assert result.stopped == "max_steps"
    assert result.llm_calls == 3


def test_base_case_is_solved_before_the_first_question() -> None:
    session = Session()
    Agent(ScriptedClient([completion("ok")])).ask("?", session)
    assert list(session.runs) == ["run_0"]


def test_every_tool_has_a_flat_schema_and_a_session_method() -> None:
    specs = tool_specs()
    assert {s["function"]["name"] for s in specs} == set(TOOLS)
    for spec in specs:
        assert hasattr(Session, spec["function"]["name"])
        text = json.dumps(spec)
        assert "$ref" not in text and "$defs" not in text and "oneOf" not in text and '"const"' not in text


def _client(tmp_path: Path) -> LLMClient:
    config = LLMConfig(
        provider="fake", model="m", base_url="http://localhost", api_key="k", cache_dir=tmp_path, rate_limit_waits=(0,)
    )
    return LLMClient(config)


def test_responses_are_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path)
    calls = []

    def create(request: dict[str, Any]) -> ChatCompletion:
        calls.append(request)
        return completion("hello")

    monkeypatch.setattr(client, "_create_with_rate_limit_waits", create)
    messages = [{"role": "user", "content": "hi"}]
    assert client.chat(messages, []).choices[0].message.content == "hello"
    assert client.chat(messages, []).choices[0].message.content == "hello"
    assert len(calls) == 1
    assert client.usage.cache_hits == 1


def _rate_limit(text: str) -> RateLimitError:
    response = httpx.Response(429, text=text, request=httpx.Request("POST", "http://localhost"))
    return RateLimitError("rate limited", response=response, body=None)


def test_daily_quota_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path)

    def create(**_: Any) -> ChatCompletion:
        raise _rate_limit("Generate content requests per day limit exceeded on Free Tier.")

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    with pytest.raises(QuotaExhaustedError):
        client.chat([{"role": "user", "content": "hi"}], [])
    assert client.usage.rate_limit_waits == 0


def test_per_minute_limit_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path)
    attempts = []

    def create(**_: Any) -> ChatCompletion:
        attempts.append(1)
        if len(attempts) == 1:
            raise _rate_limit("Requests per minute limit exceeded.")
        return completion("ok")

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    assert client.chat([{"role": "user", "content": "hi"}], []).choices[0].message.content == "ok"
    assert client.usage.rate_limit_waits == 1


@pytest.mark.parametrize("status", [401, 402, 403])
def test_access_errors_are_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    client = _client(tmp_path)

    def create(**_: Any) -> ChatCompletion:
        response = httpx.Response(status, text="refused", request=httpx.Request("POST", "http://localhost"))
        raise APIStatusError("refused", response=response, body=None)

    monkeypatch.setattr(client._client.chat.completions, "create", create)
    with pytest.raises(ProviderAccessError, match=f"\\({status}\\)"):
        client.chat([{"role": "user", "content": "hi"}], [])


def test_cached_responses_with_unlisted_fields_are_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(tmp_path)
    monkeypatch.setattr(client, "_create_with_rate_limit_waits", lambda request: completion("hello"))
    messages = [{"role": "user", "content": "hi"}]
    client.chat(messages, [])
    (path,) = tmp_path.rglob("*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "service_tier": "on_demand"}))
    assert client.chat(messages, []).choices[0].message.content == "hello"
    assert client.usage.cache_hits == 1

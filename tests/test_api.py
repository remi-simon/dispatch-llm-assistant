"""HTTP API, with a scripted LLM: no network call, no quota used."""

import json
from typing import Any

import httpx2 as httpx
from fastapi.testclient import TestClient
from openai import APIStatusError, RateLimitError
from openai.types.chat import ChatCompletion

from dispatch_assistant.agent import DEMO_QUESTIONS, Agent
from dispatch_assistant.api import create_app
from dispatch_assistant.llm import QuotaExhaustedError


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


def _client(responses: list[ChatCompletion | Exception]) -> TestClient:
    agent = Agent(ScriptedClient(responses))
    return TestClient(create_app(lambda: agent))


def test_health_info_and_demo_page() -> None:
    client = _client([])
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/api/info").json()
    assert info["examples"] == DEMO_QUESTIONS and info["provider"] is None
    page = client.get("/")
    assert page.status_code == 200 and "Dispatch LLM assistant" in page.text


def test_scenario_overview() -> None:
    overview = _client([]).get("/api/scenario").json()
    assert set(overview["zones"]) == {"A", "B", "C"}
    assert overview["fuel_prices_eur_per_mwh_th"]["gas"] == 35.0


def test_ask_returns_the_answer_the_tool_calls_and_the_solves() -> None:
    client = _client(
        [
            _completion(calls=[("set_parameter", {"path": "fuel_prices.gas", "value": 70})]),
            _completion(calls=[("solve", {"description": "gas x2"})]),
            _completion("The total cost rises to **204.81 M€**."),
        ]
    )
    response = client.post("/api/ask", json={"question": "What if the gas price doubled?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "The total cost rises to **204.81 M€**."
    assert [c["name"] for c in data["tool_calls"]] == ["set_parameter", "solve"]
    assert data["tool_calls"][1]["result"]["total_cost_meur"] == 204.81
    assert [(r["id"], r["status"], r["total_cost_meur"]) for r in data["runs"]] == [
        ("run_0", "optimal", 168.06),
        ("run_1", "optimal", 204.81),
    ]
    assert data["llm_calls"] == 3


def test_each_question_starts_from_the_base_case() -> None:
    client = _client(
        [
            _completion(calls=[("set_parameter", {"path": "fuel_prices.gas", "value": 70})]),
            _completion("Changed."),
            _completion(calls=[("get_data", {"path": "fuel_prices.gas"})]),
            _completion("35."),
        ]
    )
    client.post("/api/ask", json={"question": "Set the gas price to 70."})
    data = client.post("/api/ask", json={"question": "What is the gas price?"}).json()
    assert data["tool_calls"][0]["result"] == 35.0


def test_invalid_question_is_rejected() -> None:
    assert _client([]).post("/api/ask", json={"question": ""}).status_code == 422


def test_provider_errors_become_http_errors() -> None:
    quota = _client([QuotaExhaustedError("Daily quota of fake / m is exhausted.")])
    response = quota.post("/api/ask", json={"question": "?"})
    assert response.status_code == 429 and "Daily quota" in response.json()["detail"]

    limited = httpx.Response(429, text="slow down", request=httpx.Request("POST", "http://localhost"))
    other = _client([RateLimitError("slow down", response=limited, body=None)])
    assert other.post("/api/ask", json={"question": "?"}).status_code == 502

    large = httpx.Response(413, text="too large", request=httpx.Request("POST", "http://localhost"))
    message = "Request too large for model `m` in organization `org_123` on tokens per minute"
    rejected = _client([APIStatusError(message, response=large, body=None)])
    response = rejected.post("/api/ask", json={"question": "?"})
    assert response.status_code == 502 and "Request too large" in response.json()["detail"]
    assert "org_123" not in response.json()["detail"]


def test_missing_configuration_is_reported() -> None:
    def unconfigured() -> Agent:
        raise ValueError("Set GEMINI_API_KEY in the environment or in .env to use gemini.")

    client = TestClient(create_app(unconfigured))
    response = client.post("/api/ask", json={"question": "?"})
    assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["detail"]
    assert client.get("/api/info").json()["model"] is None

"""HTTP API and demo page.

``POST /api/ask`` answers a question with the agent and returns the answer together with the
tool calls and the solves behind it. ``GET /`` serves a one-page demo that calls this endpoint.

Each question runs on a fresh copy of the base scenario, so requests do not affect each other.
They are served one at a time: Pyomo models are not meant to be built concurrently, a solve
takes about a second, and the free LLM tiers allow few requests per minute anyway.

There is no authentication: every question spends the configured provider's quota, so the
service is meant to run locally or behind an access control, not on a public address.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from importlib.resources import files
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from openai import APIError
from pydantic import BaseModel, Field

from . import __version__
from .agent import DEMO_QUESTIONS, Agent
from .llm import LLMClient, LLMConfig, ProviderAccessError, QuotaExhaustedError, without_account_id
from .tools import Session


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, description="Question about the power system")


class ToolCallOut(BaseModel):
    name: str
    arguments: dict[str, Any] | str
    result: Any
    error: bool


class RunOut(BaseModel):
    id: str
    description: str
    status: str
    total_cost_meur: float | None


class AskResponse(BaseModel):
    question: str
    answer: str
    stopped: str = Field(description="'answer', or 'max_steps' when the agent ran out of steps")
    tool_calls: list[ToolCallOut]
    runs: list[RunOut]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class Info(BaseModel):
    version: str
    provider: str | None
    model: str | None
    examples: list[str]


def default_agent() -> Agent:
    """Agent on the provider configured by the environment (LLM_PROVIDER, LLM_MODEL, API keys)."""
    return Agent(LLMClient(LLMConfig.from_env()))


def create_app(agent_factory: Callable[[], Agent] = default_agent) -> FastAPI:
    """Build the application; ``agent_factory`` is called once, at the first question."""
    app = FastAPI(
        title="Dispatch LLM assistant",
        version=__version__,
        description="Answers what-if questions on a power dispatch model by driving it through typed tools.",
    )
    lock = threading.Lock()
    agent_lock = threading.Lock()
    agents: list[Agent] = []

    def agent() -> Agent:
        with agent_lock:
            if not agents:
                try:
                    agents.append(agent_factory())
                except ValueError as exc:  # missing API key or unknown provider
                    raise HTTPException(503, f"The LLM is not configured: {exc}") from exc
            return agents[0]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/info")
    def info() -> Info:
        config = None
        try:
            client = agent().client
            config = client.config if isinstance(client, LLMClient) else None
        except HTTPException:
            pass
        return Info(
            version=__version__,
            provider=config.provider if config else None,
            model=config.model if config else None,
            examples=DEMO_QUESTIONS,
        )

    @app.get("/api/scenario")
    def scenario() -> dict[str, Any]:
        """Parameters of the base scenario: zones, units, prices, lines."""
        overview: dict[str, Any] = Session().get_data()
        return overview

    @app.post("/api/ask")
    def ask(request: AskRequest) -> AskResponse:
        """Answer a question; the answer is Markdown."""
        session = Session()
        with lock:
            try:
                result = agent().ask(request.question, session)
            except QuotaExhaustedError as exc:
                raise HTTPException(429, str(exc)) from exc
            except ProviderAccessError as exc:
                raise HTTPException(502, str(exc)) from exc
            except APIError as exc:
                raise HTTPException(502, f"The LLM provider returned an error: {without_account_id(str(exc))}") from exc
        return AskResponse(
            question=request.question,
            answer=result.answer,
            stopped=result.stopped,
            tool_calls=[
                ToolCallOut(name=c.name, arguments=c.arguments, result=c.result, error=c.error)
                for c in result.tool_calls
            ],
            runs=[
                RunOut(
                    id=run_id,
                    description=session.run_descriptions[run_id],
                    status=run.status,
                    total_cost_meur=round(run.total_cost / 1e6, 2) if run.optimal else None,
                )
                for run_id, run in session.runs.items()
            ],
            llm_calls=result.llm_calls,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            seconds=round(result.seconds, 2),
        )

    page = (files("dispatch_assistant") / "static" / "index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo() -> str:
        return page

    return app

"""Provider-agnostic LLM client, through the OpenAI-compatible chat completions API.

Gemini, Groq, Mistral, OpenRouter and Ollama all expose this API, so switching provider only
changes the base URL, the model name and the API key. Responses are cached on disk, keyed by
the full request, so that re-running an evaluation does not spend the free-tier quota again.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import APIStatusError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletion

PROVIDERS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-3.5-flash-lite",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "model": "mistral-small-latest",
    },
    "ollama": {"base_url": "http://localhost:11434/v1", "api_key_env": "", "model": "qwen3:8b"},
}


class QuotaExhaustedError(RuntimeError):
    """The provider's daily quota is used up: retrying within minutes will not help."""


class ProviderAccessError(RuntimeError):
    """The provider refuses the key: invalid, without access to the model, or without a subscription."""


ACCESS_ERRORS = {
    401: "the API key is invalid",
    402: "the account has no active plan or credit for this API",
    403: "the API key has no access to this model",
}


# Provider error messages name the account (e.g. "in organization `org_...`").
_ACCOUNT_ID = re.compile(r" in organization `[^`]*`")


def without_account_id(message: str) -> str:
    """A provider error message without the account identifier, to record or show it."""
    return _ACCOUNT_ID.sub("", message)


def _is_daily_quota(exc: RateLimitError) -> bool:
    text = exc.response.text.lower()
    return "per day" in text or "perday" in text


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    base_url: str
    api_key: str
    reasoning_effort: str | None = None
    temperature: float | None = 0.0
    max_retries: int = 2  # SDK retries for transient errors
    rate_limit_waits: tuple[float, ...] = (10, 20, 40, 60, 60, 60)  # seconds, for 429 errors
    timeout: float = 120.0
    cache_dir: Path | None = Path(".cache/llm")

    @classmethod
    def from_env(cls, provider: str | None = None, model: str | None = None) -> LLMConfig:
        """Build the configuration from LLM_* environment variables, with per-provider defaults."""
        provider = provider or os.environ.get("LLM_PROVIDER", "gemini")
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {provider!r}. Known providers: {sorted(PROVIDERS)}")
        defaults = PROVIDERS[provider]
        key_env = defaults["api_key_env"]
        api_key = os.environ.get(key_env, "") if key_env else "ollama"
        if not api_key:
            raise ValueError(f"Set {key_env} in the environment or in .env to use {provider}.")
        cache = os.environ.get("LLM_CACHE_DIR", ".cache/llm")
        return cls(
            provider=provider,
            model=model or os.environ.get("LLM_MODEL", defaults["model"]),
            base_url=os.environ.get("LLM_BASE_URL", defaults["base_url"]),
            api_key=api_key,
            reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "low" if provider == "gemini" else None),
            cache_dir=Path(cache) if cache else None,
        )


@dataclass
class Usage:
    """Counters accumulated over the calls of one client."""

    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    rate_limit_waits: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def add(self, response: ChatCompletion, seconds: float, cached: bool) -> None:
        prompt = response.usage.prompt_tokens if response.usage else 0
        completion = response.usage.completion_tokens if response.usage else 0
        self.calls += 1
        self.cache_hits += cached
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.seconds += seconds
        self.history.append({"prompt_tokens": prompt, "completion_tokens": completion, "seconds": round(seconds, 2)})


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config
        # The SDK retries transient errors with a short backoff; rate limits are handled in chat(),
        # because free tiers enforce per-minute quotas that need longer waits.
        self._client = OpenAI(
            api_key=config.api_key, base_url=config.base_url, max_retries=config.max_retries, timeout=config.timeout
        )
        self.usage = Usage()

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatCompletion:
        request: dict[str, Any] = {"model": self.config.model, "messages": messages, "tools": tools}
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if self.config.reasoning_effort:
            request["reasoning_effort"] = self.config.reasoning_effort

        path = self._cache_path(request)
        if path is not None and path.exists():
            data = json.loads(path.read_text())
            # Providers may send values the SDK's model does not list (Groq: service_tier "on_demand"), which
            # it accepts when parsing a live response but not when validating a cached one. The field is unused.
            data.pop("service_tier", None)
            response = ChatCompletion.model_validate(data)
            self.usage.add(response, 0.0, cached=True)
            return response

        start = time.perf_counter()
        response = self._create_with_rate_limit_waits(request)
        self.usage.add(response, time.perf_counter() - start, cached=False)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(response.model_dump_json())
        return response

    def _create_with_rate_limit_waits(self, request: dict[str, Any]) -> ChatCompletion:
        for wait in (*self.config.rate_limit_waits, None):
            try:
                response: ChatCompletion = self._client.chat.completions.create(**request)
                return response
            except RateLimitError as exc:
                if _is_daily_quota(exc):
                    raise QuotaExhaustedError(
                        f"Daily quota of {self.config.provider} / {self.config.model} is exhausted. "
                        "Wait for the reset, or switch model or provider (LLM_MODEL, LLM_PROVIDER)."
                    ) from exc
                if wait is None:
                    raise
                retry_after = exc.response.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else wait
                self.usage.rate_limit_waits += 1
                time.sleep(delay)
            except APIStatusError as exc:
                if exc.status_code in ACCESS_ERRORS:
                    raise ProviderAccessError(
                        f"{self.config.provider} / {self.config.model} refused the request ({exc.status_code}): "
                        f"{ACCESS_ERRORS[exc.status_code]}. Check the key and the account in the provider's console."
                    ) from exc
                raise
        raise AssertionError("unreachable")

    def _cache_path(self, request: dict[str, Any]) -> Path | None:
        if self.config.cache_dir is None:
            return None
        key = json.dumps({"base_url": self.config.base_url, **request}, sort_keys=True, default=str)
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self.config.cache_dir / self.config.provider / f"{digest}.json"

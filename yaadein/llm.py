"""The text-generation backend used to distill transcripts into memory
candidates during extraction (see extractor.py's DISTILL stage).

Two backends implement `TextGenerator`:
- `OpenRouterGenerator`: hosted models, nothing loaded locally. The default
  whenever an OpenRouter key is configured.
- `OllamaGenerator`: a model on the local Ollama server.

`build_generator()` returns the one `config.LLM_PROVIDER` selects.
"""

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional, Protocol, Sequence

import httpx

logger = logging.getLogger(__name__)


class TextGenerator(Protocol):
    """Anything that can complete a prompt and return generated text."""

    def generate(self, prompt: str) -> str:
        """Complete `prompt` and return the generated text (tests inject fakes here)."""
        ...


class CallLog:
    """Which model answered each call made on the current thread, and at what
    cost. Extraction runs one transcript per thread, so the extractor takes the
    log after a pass and writes it to the audit trail."""

    def __init__(self):
        self._local = threading.local()

    def add(self, model: str, cost_usd: float = 0.0) -> None:
        self._entries().append({"model": model, "cost_usd": round(cost_usd, 6)})

    def take(self) -> list:
        """Return this thread's calls since the last take, and start a new log."""
        entries = self._entries()
        self._local.entries = []
        return entries

    def _entries(self) -> list:
        if not hasattr(self._local, "entries"):
            self._local.entries = []
        return self._local.entries


class GenerationError(RuntimeError):
    """A model call failed. Extraction records the error and leaves the
    transcript unprocessed, so the next pass retries it; nothing is lost."""


class BudgetExceeded(GenerationError):
    """This month's hosted-model budget is used up."""


class SpendLedger:
    """Month-by-month record of hosted-model spend, persisted as JSON so the
    budget holds across restarts.

    Thread-safe within the daemon (the watcher and /memory/extract can extract
    at the same time). The cap is checked before each call and charged after,
    so concurrent calls can overshoot it by at most one call each, a few cents.
    """

    def __init__(self, path: Path, monthly_budget_usd: float):
        self._path = path
        self._budget = monthly_budget_usd
        self._lock = threading.Lock()

    @staticmethod
    def _month() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    def _load(self) -> dict:
        try:
            data = json.loads(self._path.read_text())
            return data if isinstance(data, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def spent_this_month(self) -> float:
        with self._lock:
            return float(self._load().get(self._month(), 0.0))

    def check(self) -> None:
        """Raise BudgetExceeded once this month's spend has reached the cap."""
        spent = self.spent_this_month()
        if spent >= self._budget:
            raise BudgetExceeded(
                f"monthly LLM budget of ${self._budget:.2f} reached (${spent:.4f} spent in "
                f"{self._month()}); extraction resumes next month, or raise "
                "YAADEIN_LLM_MONTHLY_BUDGET_USD"
            )

    def record(self, cost_usd: float) -> None:
        """Add one call's cost to this month's total (written atomically)."""
        if cost_usd <= 0:
            return
        with self._lock:
            data = self._load()
            month = self._month()
            data[month] = round(float(data.get(month, 0.0)) + cost_usd, 6)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(data, indent=2) + "\n")
            temporary.replace(self._path)


# Worth retrying: timeouts, conflicts, rate limits and upstream/provider outages.
_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class OpenRouterGenerator:
    """TextGenerator backed by hosted models on OpenRouter.

    - Privacy: every request sets `provider.data_collection = "deny"`, so
      OpenRouter only routes to providers that neither store nor train on
      prompts. Transcripts are also redacted before they reach any generator.
    - Resilience: `models` is an ordered fallback list that OpenRouter walks
      when a model is unavailable; transient failures (rate limits, 5xx,
      network errors) are retried here with exponential backoff.
    - Cost: each response's reported cost is charged to a SpendLedger, which
      refuses further calls once the monthly budget is reached.
    """

    def __init__(
        self,
        api_key: str,
        models: Sequence[str],
        *,
        ledger: SpendLedger,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout_seconds: float = 180.0,
        max_attempts: int = 3,
        backoff_seconds: float = 2.0,
        max_output_tokens: int = 16000,
        reasoning_tokens: Optional[int] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        if not api_key:
            raise GenerationError(
                "no OpenRouter API key: set OPENROUTER_API_KEY, or YAADEIN_LLM_PROVIDER=ollama to run locally"
            )
        if not models:
            raise GenerationError("YAADEIN_OPENROUTER_MODELS lists no models")
        self._models = list(models)
        self._ledger = ledger
        self.calls = CallLog()
        self._max_attempts = max(1, max_attempts)
        self._backoff_seconds = backoff_seconds
        self._max_output_tokens = max_output_tokens
        self._reasoning_tokens = reasoning_tokens
        self._timeout_seconds = timeout_seconds
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}", "X-Title": "Yaadein"},
        )

    def generate(self, prompt: str) -> str:
        """Complete `prompt` with the first available model; raise GenerationError on failure."""
        self._ledger.check()
        payload = {
            "models": self._models,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": self._max_output_tokens,
            "provider": {"data_collection": "deny"},
            # Thinking still happens; only the answer comes back. A cap bounds how
            # long a thinking model can reason (it counts toward max_tokens).
            "reasoning": {"exclude": True, **({"max_tokens": self._reasoning_tokens} if self._reasoning_tokens else {})},
            "usage": {"include": True},
        }
        failure = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            try:
                status, body = self._post(payload)
            except httpx.TransportError as error:
                failure = f"network error ({type(error).__name__})"
            else:
                if status == 200:
                    return self._content(body)
                failure = f"HTTP {status}: {self._error_message(body)}"
                if status not in _RETRYABLE_STATUS:
                    raise GenerationError(f"OpenRouter request failed, {failure}")
            if attempt < self._max_attempts:
                delay = self._backoff_seconds * 4 ** (attempt - 1)
                logger.warning(
                    "OpenRouter attempt %d/%d failed (%s); retrying in %.0fs",
                    attempt, self._max_attempts, failure, delay,
                )
                time.sleep(delay)
        raise GenerationError(f"OpenRouter request failed after {self._max_attempts} attempts, {failure}")

    def _post(self, payload: dict) -> tuple:
        """(status, body bytes) of one request, read as a stream under a total
        deadline of timeout_seconds. The client's own timeout only limits the
        gap between bytes, and OpenRouter keeps a slow request alive with
        filler bytes, so without this a stuck upstream never times out.
        Running out of time is not retried: the same request would run as long."""
        deadline = time.monotonic() + self._timeout_seconds
        with self._client.stream("POST", "/chat/completions", json=payload) as response:
            chunks = []
            for chunk in response.iter_bytes():
                chunks.append(chunk)
                if time.monotonic() > deadline:
                    raise GenerationError(f"OpenRouter gave no answer within {self._timeout_seconds:.0f}s")
            return response.status_code, b"".join(chunks)

    def _content(self, raw: bytes) -> str:
        try:
            body = json.loads(raw)
        except ValueError as error:
            raise GenerationError("OpenRouter returned a response that isn't JSON") from error
        if not isinstance(body, dict):
            raise GenerationError("OpenRouter returned a response that isn't a JSON object")
        # A 200 can still carry an error object, e.g. when the upstream provider fails.
        if body.get("error"):
            raise GenerationError(f"OpenRouter returned an error: {self._describe(body['error'])}")
        cost = float((body.get("usage") or {}).get("cost") or 0)
        self._ledger.record(cost)
        self.calls.add(str(body.get("model") or self._models[0]), cost)
        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        if not content.strip():
            raise GenerationError(
                f"{body.get('model', 'the model')} returned no text (finish_reason={choice.get('finish_reason')})"
            )
        logger.info("extraction model: %s", body.get("model"))
        return content

    @classmethod
    def _error_message(cls, raw: bytes) -> str:
        try:
            return cls._describe(json.loads(raw).get("error", ""))
        except (ValueError, AttributeError):
            return raw.decode("utf-8", "replace")[:300]

    @staticmethod
    def _describe(error) -> str:
        message = error.get("message", error) if isinstance(error, dict) else error
        return str(message)[:300]


class OllamaGenerator:
    """TextGenerator backed by a local Ollama LLM (see config.LLM_MODEL)."""

    def __init__(self):
        from llama_index.llms.ollama import Ollama
        from config import LLM_MODEL, LLM_TIMEOUT_SECONDS, OLLAMA_BASE_URL

        self._model = LLM_MODEL
        self._llm = Ollama(
            model=LLM_MODEL, base_url=OLLAMA_BASE_URL,
            request_timeout=LLM_TIMEOUT_SECONDS, context_window=8192,
        )
        self.calls = CallLog()

    def generate(self, prompt: str) -> str:
        """Send `prompt` to the local LLM and return its completion text."""
        text = self._llm.complete(prompt).text
        self.calls.add(f"ollama/{self._model}")
        return text


@lru_cache(maxsize=1)
def _spend_ledger() -> SpendLedger:
    """One ledger per process, shared by every generator, so concurrent calls
    from different generators never lose each other's spend."""
    from config import LLM_MONTHLY_BUDGET_USD, MEMORY_LLM_SPEND_LOG

    return SpendLedger(MEMORY_LLM_SPEND_LOG, LLM_MONTHLY_BUDGET_USD)


@lru_cache(maxsize=4)
def build_generator(
    max_output_tokens: int = 16000,
    timeout_seconds: Optional[float] = None,
    reasoning_tokens: Optional[int] = None,
) -> TextGenerator:
    """The process-wide generator for config.LLM_PROVIDER. Cached (per output
    budget), so every extraction reuses one HTTP connection pool instead of
    building a client per call. A long job, like the profile page (tens of
    thousands of tokens in, and a thinking model reasons before answering),
    asks for a bigger output budget and timeout, and caps its thinking."""
    from config import (
        LLM_MONTHLY_BUDGET_USD, LLM_PROVIDER, LLM_TIMEOUT_SECONDS,
        OPENROUTER_API_KEY, OPENROUTER_BASE_URL, OPENROUTER_MODELS,
    )

    if LLM_PROVIDER == "openrouter":
        logger.info("extraction LLM: OpenRouter (%s), budget $%.2f/month", ", ".join(OPENROUTER_MODELS), LLM_MONTHLY_BUDGET_USD)
        return OpenRouterGenerator(
            OPENROUTER_API_KEY,
            OPENROUTER_MODELS,
            ledger=_spend_ledger(),
            base_url=OPENROUTER_BASE_URL,
            timeout_seconds=timeout_seconds or LLM_TIMEOUT_SECONDS,
            max_output_tokens=max_output_tokens,
            reasoning_tokens=reasoning_tokens,
        )
    if LLM_PROVIDER == "ollama":
        logger.info("extraction LLM: local Ollama")
        return OllamaGenerator()
    raise GenerationError(f"unknown YAADEIN_LLM_PROVIDER '{LLM_PROVIDER}' (use 'openrouter' or 'ollama')")

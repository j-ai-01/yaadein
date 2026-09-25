"""OpenRouterGenerator and SpendLedger, exercised against a fake HTTP transport:
no network, no API key, no cost."""

import json

import httpx
import pytest

from yaadein.llm import (
    BudgetExceeded,
    GenerationError,
    OpenRouterGenerator,
    SpendLedger,
)

KEY = "sk-or-v1-test-key-never-logged"


def reply(content="[]", *, cost=0.0012, model="qwen/qwen3.7-flash", status=200, body=None):
    payload = body if body is not None else {
        "model": model,
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": cost},
    }
    return httpx.Response(status, json=payload)


def make(tmp_path, responses, *, budget=2.0, max_attempts=3):
    """A generator whose HTTP calls return `responses` in order; also returns the seen requests."""
    seen, queue = [], list(responses)

    def handler(request):
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    ledger = SpendLedger(tmp_path / "spend.json", budget)
    generator = OpenRouterGenerator(
        KEY,
        ["qwen/qwen3.7-flash", "google/gemma-4-26b-a4b-it"],
        ledger=ledger,
        backoff_seconds=0,
        max_attempts=max_attempts,
        transport=httpx.MockTransport(handler),
    )
    return generator, ledger, seen


def test_success_returns_text_and_sends_private_fallback_request(tmp_path):
    generator, ledger, seen = make(tmp_path, [reply('[{"content": "x"}]')])
    assert generator.generate("distill this") == '[{"content": "x"}]'

    request = seen[0]
    body = json.loads(request.content)
    assert request.url.path.endswith("/chat/completions")
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert body["models"] == ["qwen/qwen3.7-flash", "google/gemma-4-26b-a4b-it"], "ordered fallback list"
    assert body["provider"] == {"data_collection": "deny"}, "only providers that don't store or train on data"
    assert body["messages"] == [{"role": "user", "content": "distill this"}]
    assert ledger.spent_this_month() == pytest.approx(0.0012)


def test_rate_limit_is_retried_then_succeeds(tmp_path):
    generator, _, seen = make(tmp_path, [reply(status=429, body={"error": {"message": "rate limited"}}), reply("ok")])
    assert generator.generate("p") == "ok"
    assert len(seen) == 2


def test_network_errors_are_retried(tmp_path):
    generator, _, seen = make(tmp_path, [httpx.ConnectError("reset"), reply("ok")])
    assert generator.generate("p") == "ok"
    assert len(seen) == 2


def test_gives_up_after_max_attempts(tmp_path):
    outage = [reply(status=503, body={"error": {"message": "upstream down"}}) for _ in range(3)]
    generator, _, seen = make(tmp_path, outage)
    with pytest.raises(GenerationError, match="after 3 attempts.*upstream down"):
        generator.generate("p")
    assert len(seen) == 3


def test_auth_and_credit_errors_fail_fast_without_leaking_the_key(tmp_path):
    for status in (401, 402, 403):
        generator, _, seen = make(tmp_path, [reply(status=status, body={"error": {"message": "nope"}})])
        with pytest.raises(GenerationError) as caught:
            generator.generate("p")
        assert len(seen) == 1, f"HTTP {status} must not be retried"
        assert KEY not in str(caught.value)


def test_error_inside_a_200_response_is_an_error(tmp_path):
    generator, ledger, _ = make(tmp_path, [reply(body={"error": {"message": "provider crashed"}})])
    with pytest.raises(GenerationError, match="provider crashed"):
        generator.generate("p")
    assert ledger.spent_this_month() == 0


def test_empty_answer_is_an_error(tmp_path):
    generator, _, _ = make(tmp_path, [reply("   ")])
    with pytest.raises(GenerationError, match="returned no text"):
        generator.generate("p")


def test_budget_blocks_calls_once_reached(tmp_path):
    generator, ledger, seen = make(tmp_path, [reply(cost=0.6), reply(cost=0.6)], budget=1.0)
    generator.generate("first")
    generator.generate("second")  # starts under the cap, overshoots it by one call
    with pytest.raises(BudgetExceeded, match=r"\$1\.00"):
        generator.generate("third")
    assert len(seen) == 2, "no request is sent once the budget is spent"
    assert ledger.spent_this_month() == pytest.approx(1.2)


def test_spend_persists_across_restarts_and_is_per_month(tmp_path, monkeypatch):
    path = tmp_path / "spend.json"
    SpendLedger(path, 2.0).record(0.25)
    assert SpendLedger(path, 2.0).spent_this_month() == pytest.approx(0.25)

    monkeypatch.setattr(SpendLedger, "_month", staticmethod(lambda: "2099-01"))
    assert SpendLedger(path, 2.0).spent_this_month() == 0, "a new month starts from zero"


def test_corrupt_ledger_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "spend.json"
    path.write_text("{not json")
    ledger = SpendLedger(path, 2.0)
    assert ledger.spent_this_month() == 0
    ledger.record(0.1)
    assert ledger.spent_this_month() == pytest.approx(0.1)


def test_missing_key_or_models_is_a_clear_configuration_error(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.json", 2.0)
    with pytest.raises(GenerationError, match="no OpenRouter API key"):
        OpenRouterGenerator("", ["m"], ledger=ledger)
    with pytest.raises(GenerationError, match="lists no models"):
        OpenRouterGenerator(KEY, [], ledger=ledger)


@pytest.fixture
def fresh_build_generator():
    """build_generator() caches one generator per process; start and end each test with it cleared."""
    import yaadein.llm as llm
    llm.build_generator.cache_clear()
    yield llm.build_generator
    llm.build_generator.cache_clear()


def test_build_generator_follows_the_configured_provider(monkeypatch, fresh_build_generator):
    import config
    import yaadein.llm as llm

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    assert isinstance(fresh_build_generator(), OpenRouterGenerator)

    fresh_build_generator.cache_clear()
    monkeypatch.setattr(llm, "OllamaGenerator", lambda: "local-generator")
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert fresh_build_generator() == "local-generator"

    fresh_build_generator.cache_clear()
    monkeypatch.setattr(config, "LLM_PROVIDER", "carrier-pigeon")
    with pytest.raises(GenerationError, match="unknown YAADEIN_LLM_PROVIDER"):
        fresh_build_generator()


def test_generator_is_built_once_and_reused(monkeypatch, fresh_build_generator):
    import config

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    assert fresh_build_generator() is fresh_build_generator(), "one HTTP connection pool per process"


def test_a_long_job_gets_its_own_budget_but_shares_the_spend_ledger(monkeypatch, fresh_build_generator):
    import config

    monkeypatch.setattr(config, "OPENROUTER_API_KEY", KEY)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openrouter")
    everyday = fresh_build_generator()
    long_job = fresh_build_generator(60000, 900.0)
    assert everyday is fresh_build_generator(), "cached per budget"
    assert (everyday._max_output_tokens, long_job._max_output_tokens) == (16000, 60000)
    assert long_job._client.timeout.read == 900.0
    assert everyday._ledger is long_job._ledger


def test_thinking_is_capped_only_when_asked(tmp_path):
    generator, _, seen = make(tmp_path, [reply("page"), reply("page")])
    generator.generate("x")
    capped = OpenRouterGenerator(
        KEY, ["qwen/qwen3.7-flash"], ledger=SpendLedger(tmp_path / "s2.json", 2.0),
        reasoning_tokens=16000, transport=httpx.MockTransport(lambda r: (seen.append(r), reply("page"))[1]),
    )
    capped.generate("x")
    assert json.loads(seen[0].content)["reasoning"] == {"exclude": True}
    assert json.loads(seen[1].content)["reasoning"] == {"exclude": True, "max_tokens": 16000}


def test_a_request_kept_alive_with_filler_still_times_out_and_is_not_retried(tmp_path):
    import time

    calls = []

    def dripping(request):
        calls.append(request)

        def body():
            for _ in range(50):  # OpenRouter-style keep-alive whitespace, never an answer
                time.sleep(0.02)
                yield b" "
        return httpx.Response(200, content=body())

    generator = OpenRouterGenerator(
        KEY, ["qwen/qwen3.7-flash"], ledger=SpendLedger(tmp_path / "spend.json", 2.0),
        timeout_seconds=0.1, backoff_seconds=0, transport=httpx.MockTransport(dripping),
    )
    started = time.monotonic()
    with pytest.raises(GenerationError, match="no answer within"):
        generator.generate("x")
    assert time.monotonic() - started < 0.5 and len(calls) == 1

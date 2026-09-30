"""The background loops: a crash restarts the loop instead of ending it, a hung
job times out so later jobs still run, and /health reports each loop's activity."""

import asyncio
import threading

from fastapi.testclient import TestClient

import server


def test_supervised_loop_restarts_after_a_crash(monkeypatch):
    runs = []
    real_sleep = asyncio.sleep
    monkeypatch.setattr(server.asyncio, "sleep", lambda seconds: real_sleep(0))

    async def body():
        runs.append(1)
        if len(runs) < 3:
            raise RuntimeError("boom")
        await real_sleep(3600)

    async def scenario():
        server._supervise("test-loop", body)
        for _ in range(50):
            if len(runs) >= 3:
                break
            await real_sleep(0.01)

    asyncio.run(scenario())
    assert len(runs) == 3
    assert "last_crash_at" in server._loop_state["test-loop"]


def test_a_hung_job_times_out_and_the_next_one_runs(monkeypatch):
    monkeypatch.setitem(server.JOB_LIMIT_SECONDS, "test-worker", 0.05)
    release = threading.Event()

    async def scenario():
        try:
            await server._in_worker("test-worker", release.wait)
            raise AssertionError("expected a timeout")
        except asyncio.TimeoutError:
            pass
        # The stuck thread is abandoned; a fresh worker runs the next job.
        return await server._in_worker("test-worker", lambda: "next job ran")

    try:
        assert asyncio.run(scenario()) == "next job ran"
    finally:
        release.set()


def test_health_reports_the_loops():
    body = TestClient(server.app).get("/health").json()
    assert body["status"] == "ok"
    assert isinstance(body["loops"], dict)

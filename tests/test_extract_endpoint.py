# tests/test_extract_endpoint.py
from fastapi.testclient import TestClient

import server


def test_extract_queues_background_extraction(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        server, "_run_extraction",
        lambda *args: calls.append(args),
    )
    transcript = tmp_path / "session.jsonl"
    transcript.write_text("{}")
    client = TestClient(server.app)
    resp = client.post("/memory/extract", json={
        "transcript_path": str(transcript),
        "project_path": "/some/repo",
        "session_id": "sess-1",
    })
    assert resp.status_code == 200
    assert resp.json()["status"] == "queued"
    assert calls == [(str(transcript), "/some/repo", "sess-1", "claude-code", "claude-jsonl")]


def test_extract_404_for_missing_transcript(tmp_path):
    client = TestClient(server.app)
    resp = client.post("/memory/extract", json={
        "transcript_path": str(tmp_path / "nope.jsonl"),
    })
    assert resp.status_code == 404
    assert "error" in resp.json()


def test_goal_backfill_searches_each_transcript_once(tmp_path, monkeypatch):
    import types as pytypes

    root = tmp_path / "projects" / "p"
    root.mkdir(parents=True)
    (root / "a.jsonl").write_text("{}")
    searched = []

    class FakeExtractor:
        def find_goals(self, path, harness, project_path, session_id, fmt):
            searched.append(path.name)
            return pytypes.SimpleNamespace(written=["mem_1"], error=None)

    import yaadein.extractor as extractor_module
    monkeypatch.setattr(extractor_module, "build_extractor", lambda: FakeExtractor())
    monkeypatch.setattr(server, "MEMORY_GOALS_LOG", tmp_path / ".goals.json")
    monkeypatch.setattr(server, "MEMORY_WATCH_SOURCES", [
        {"root": str(tmp_path / "projects"), "glob": "*/*.jsonl", "harness": "claude-code", "format": "claude-jsonl"},
    ])

    resp = TestClient(server.app).post("/memory/goals/backfill?days=30")
    assert resp.json() == {"status": "queued", "days": 30}
    assert searched == ["a.jsonl"]
    server._run_goal_backfill(30)
    assert searched == ["a.jsonl"], "unchanged transcript not searched twice"
    (root / "a.jsonl").write_text('{"grew": true}')
    server._run_goal_backfill(30)
    assert searched == ["a.jsonl", "a.jsonl"]


def test_a_second_daemon_on_the_same_data_refuses_to_start(tmp_path):
    import fcntl
    import os
    import subprocess
    import sys

    held = open(tmp_path / ".daemon.lock", "w")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    probe = subprocess.run(
        [sys.executable, "-c", "import server; server._hold_single_instance_lock()"],
        env={**os.environ, "YAADEIN_DATA_DIR": str(tmp_path)},
        capture_output=True, text=True, timeout=60,
    )
    assert probe.returncode != 0 and "another Yaadein daemon" in probe.stderr
    held.close()
    free = subprocess.run(
        [sys.executable, "-c", "import server; server._hold_single_instance_lock(); print('ok')"],
        env={**os.environ, "YAADEIN_DATA_DIR": str(tmp_path)},
        capture_output=True, text=True, timeout=60,
    )
    assert free.returncode == 0 and "ok" in free.stdout


def test_profile_page_carries_its_notes_and_a_memory_can_be_marked_wrong(tmp_path, monkeypatch):
    import math

    from yaadein.service import MemoryService
    from yaadein.store import MemoryStore
    from yaadein.vector_index import MemoryVectorIndex

    class Flat:
        def embed(self, text):
            return [1 / math.sqrt(2), 1 / math.sqrt(2)]

    service = MemoryService(store=MemoryStore(tmp_path / "m.db"),
                            vector_index=MemoryVectorIndex(tmp_path / "c", Flat(), "t_endpoint"))
    monkeypatch.setattr(server, "get_memory_service", lambda: service)
    client = TestClient(server.app)
    assert client.get("/memory/profile").status_code == 404

    onnx = service.propose(content="Yaadein moves search to ONNX", category="decision",
                           scope_type="user", scope_key="*", confidence=0.9, evidence="move to ONNX",
                           said_by="assistant")
    service.save_profile({"id": "prof_1", "created_at": "2026-09-25T10:00:00+00:00",
                          "content": "- Search moves to ONNX [1]", "sources": {"1": onnx.id},
                          "memory_count": 1, "audit_mark": 1})
    page = client.get("/memory/profile").json()
    assert page["notes"]["1"]["evidence"] == "move to ONNX" and page["notes"]["1"]["said_by"] == "assistant"

    assert client.post(f"/memory/{onnx.id}/wrong").json() == {"id": onnx.id, "status": "archived"}
    assert service.get(onnx.id).status == "archived"
    assert client.post("/memory/mem_nope/wrong").status_code == 404

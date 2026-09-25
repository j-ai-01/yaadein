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

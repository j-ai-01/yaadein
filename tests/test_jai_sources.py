"""J.ai is a default transcript source: its chats and agent runs arrive as
separate, traceable feeds, however the daemon is started."""

import importlib
import json

import config
from yaadein.transcript import get_parser


def jai_sources(module):
    return {source["harness"]: source for source in module._DEFAULT_WATCH_SOURCES if source["harness"].startswith("jai-")}


def test_jai_chats_and_runs_are_default_sources():
    sources = jai_sources(config)
    assert sources["jai-chat"]["glob"] == "chat-*.jsonl"
    assert sources["jai-run"]["glob"] == "run-*.jsonl"
    for source in sources.values():
        assert source["format"] == "codex-jsonl"
        assert source["root"] == config.JAI_TRANSCRIPTS_DIR


def test_jai_transcript_folder_can_be_moved(monkeypatch, tmp_path):
    monkeypatch.setenv("YAADEIN_JAI_TRANSCRIPTS", str(tmp_path))
    try:
        reloaded = importlib.reload(config)
        assert all(source["root"] == str(tmp_path) for source in jai_sources(reloaded).values())
    finally:
        monkeypatch.delenv("YAADEIN_JAI_TRANSCRIPTS")
        importlib.reload(config)


def test_parses_lines_exactly_as_jai_writes_them(tmp_path):
    """Contract with J.ai's server.js (appendYaadeinTurn): keep in step with it."""
    transcript = tmp_path / "run-abc123.jsonl"
    lines = [
        {"type": "response_item", "timestamp": "2026-09-25T10:00:00Z", "cwd": "/Users/me/workplace/Assistant", "session_id": "run-abc123",
         "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Task: plan my flat purchases"}]}},
        {"type": "response_item", "timestamp": "2026-09-25T10:20:00Z", "cwd": "/Users/me/workplace/Assistant", "session_id": "run-abc123",
         "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Final answer: buy the Acme 42."}]}},
    ]
    transcript.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    turns = get_parser("codex-jsonl")(transcript)
    assert [(turn.role, turn.text) for turn in turns] == [
        ("user", "Task: plan my flat purchases"),
        ("assistant", "Final answer: buy the Acme 42."),
    ]

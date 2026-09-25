import json
from yaadein.transcript import (
    Turn,
    parse_codex_transcript,
    parse_transcript,
    transcript_windows,
)


def write_jsonl(path, entries):
    path.write_text("\n".join(json.dumps(e) for e in entries))


def user_str(text):
    return {"type": "user", "message": {"role": "user", "content": text}}


def assistant_blocks(blocks):
    return {"type": "assistant", "message": {"role": "assistant", "content": blocks}}


def test_parses_user_strings_and_assistant_text(tmp_path):
    p = tmp_path / "s.jsonl"
    write_jsonl(p, [
        {"type": "file-history-snapshot"},
        user_str("I prefer pytest over unittest"),
        assistant_blocks([
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "Noted, pytest it is."},
        ]),
    ])
    turns = parse_transcript(p)
    assert turns == [
        Turn("user", "I prefer pytest over unittest"),
        Turn("assistant", "Noted, pytest it is."),
    ]


def test_tool_use_summarized_and_tool_results_skipped(tmp_path):
    p = tmp_path / "s.jsonl"
    write_jsonl(p, [
        assistant_blocks([
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
        ]),
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "content": "file1\nfile2"},
        ]}},
    ])
    turns = parse_transcript(p)
    assert turns == [Turn("assistant", "Checking. [tool: Bash]")]


def test_skips_malformed_lines_and_harness_injected_user_text(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text(
        "not json at all\n"
        + json.dumps(user_str("<system-reminder>ignore</system-reminder>")) + "\n"
        + json.dumps(user_str("real question"))
    )
    assert parse_transcript(p) == [Turn("user", "real question")]


def test_windows_format_roles():
    turns = [Turn("user", "hi"), Turn("assistant", "hello")]
    assert transcript_windows(turns, max_chars=1000) == [(2, "USER: hi\nASSISTANT: hello")]


def test_windows_read_every_turn_within_the_budget():
    turns = [Turn("user", f"message number {i} " + "x" * 30) for i in range(20)]
    windows = transcript_windows(turns, max_chars=200)
    assert len(windows) > 1
    assert sum(count for count, _ in windows) == len(turns)
    assert all(len(text) <= 200 for _, text in windows)
    text = "\n".join(text for _, text in windows)
    assert all(f"message number {i} " in text for i in range(20))


def test_window_keeps_the_start_of_a_turn_longer_than_the_budget():
    windows = transcript_windows([Turn("user", "start " + "x" * 500), Turn("user", "next")], max_chars=40)
    assert windows[0] == (1, ("USER: start " + "x" * 500)[:40])
    assert windows[1] == (1, "USER: next")


def test_injected_turns_are_counted_but_never_read():
    turns = [
        Turn("user", "I prefer pytest"),
        Turn("user", "Base directory for this skill: ...", injected=True),
        Turn("assistant", "Noted."),
        Turn("user", "Continue from where you left off.", injected=True),
    ]
    assert transcript_windows(turns, max_chars=1000) == [(4, "USER: I prefer pytest\nASSISTANT: Noted.")]
    assert transcript_windows(turns[3:], max_chars=1000) == [(1, "")]


def test_claude_injected_entries_are_marked_not_dropped(tmp_path):
    p = tmp_path / "s.jsonl"
    skill = {"type": "text", "text": "Base directory for this skill: /x\n# Brainstorming"}
    write_jsonl(p, [
        user_str("I prefer pytest"),
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": [skill]}},
        {**user_str("This session is being continued from a previous conversation..."),
         "isCompactSummary": True},
        {**assistant_blocks([{"type": "text", "text": "subagent reply"}]), "isSidechain": True},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "text", "text": "[Request interrupted by user for tool use]"}]}},
        assistant_blocks([{"type": "text", "text": "Noted."}]),
    ])
    turns = parse_transcript(p)
    assert [t.injected for t in turns] == [False, True, True, True, True, False]
    assert transcript_windows(turns, 1000) == [(6, "USER: I prefer pytest\nASSISTANT: Noted.")]


def test_skips_entry_with_non_dict_message(tmp_path):
    p = tmp_path / "s.jsonl"
    write_jsonl(p, [
        {"type": "user", "message": "weird"},
        user_str("real question"),
    ])
    assert parse_transcript(p) == [Turn("user", "real question")]


def test_parser_registry_knows_claude_jsonl():
    from yaadein.transcript import get_parser, parse_codex_transcript, parse_transcript
    assert get_parser("claude-jsonl") is parse_transcript
    assert get_parser("codex-jsonl") is parse_codex_transcript
    assert get_parser("kiro-sessions") is None


def test_parses_codex_response_items_once(tmp_path):
    p = tmp_path / "codex.jsonl"
    write_jsonl(p, [
        {"type": "session_meta", "payload": {"cwd": "/repo"}},
        {"type": "response_item", "payload": {
            "type": "message", "role": "developer",
            "content": [{"type": "input_text", "text": "internal instructions"}],
        }},
        {"type": "response_item", "payload": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "<environment_context>skip</environment_context>"}],
        }},
        {"type": "response_item", "payload": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "Can Yaadein read Codex sessions?"}],
        }},
        {"type": "event_msg", "payload": {
            "type": "user_message",
            "message": "Can Yaadein read Codex sessions?",
        }},
        {"type": "response_item", "payload": {
            "type": "function_call", "name": "memory_briefing",
            "arguments": "{}",
        }},
        {"type": "response_item", "payload": {
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "Yes, with a Codex parser."}],
        }},
        {"type": "event_msg", "payload": {
            "type": "agent_message",
            "message": "Yes, with a Codex parser.",
        }},
        {"type": "response_item", "payload": {
            "type": "reasoning",
            "encrypted_content": "secret-ish internal blob",
        }},
    ])
    assert parse_codex_transcript(p) == [
        Turn("user", "Can Yaadein read Codex sessions?"),
        Turn("assistant", "Yes, with a Codex parser."),
    ]


def codex_user(text):
    return {"type": "response_item", "payload": {
        "type": "message", "role": "user", "content": [{"type": "input_text", "text": text}],
    }}


def test_codex_subagent_sessions_are_all_injected(tmp_path):
    p = tmp_path / "guardian.jsonl"
    write_jsonl(p, [
        {"type": "session_meta", "payload": {"source": {"subagent": {"other": "guardian"}}}},
        codex_user("The following is the Codex agent history whose request action you are assessing."),
    ])
    turns = parse_codex_transcript(p)
    assert len(turns) == 1 and turns[0].injected
    assert transcript_windows(turns, 1000) == [(1, "")]


def test_codex_attached_files_header_keeps_only_the_request(tmp_path):
    p = tmp_path / "codex.jsonl"
    write_jsonl(p, [
        {"type": "session_meta", "payload": {"source": "vscode"}},
        codex_user("# Files mentioned by the user:\n\n## shot.png: /var/folders/x/shot.png\n\n"
                   "## My request for Codex:\nSee the symbol"),
        codex_user("# Files mentioned by the user: but no request header"),
    ])
    assert parse_codex_transcript(p) == [
        Turn("user", "See the symbol"),
        Turn("user", "# Files mentioned by the user: but no request header"),
    ]


def test_non_dict_block_in_assistant_content_is_skipped(tmp_path):
    """A non-dict entry inside assistant content blocks is ignored rather than crashing."""
    p = tmp_path / "s.jsonl"
    write_jsonl(p, [
        assistant_blocks(["not-a-dict", {"type": "text", "text": "still works"}]),
    ])
    assert parse_transcript(p) == [Turn("assistant", "still works")]


def test_message_content_neither_str_nor_list_is_skipped(tmp_path):
    """An entry whose message content is neither a string nor a list produces no turn."""
    p = tmp_path / "s.jsonl"
    write_jsonl(p, [
        {"type": "user", "message": {"role": "user", "content": 42}},
        user_str("real question"),
    ])
    assert parse_transcript(p) == [Turn("user", "real question")]


def test_codex_content_neither_str_nor_list_returns_empty():
    """_text_from_codex_content returns "" for content that is neither str nor list."""
    from yaadein.transcript import _text_from_codex_content
    assert _text_from_codex_content(123, {"input_text"}) == ""


def test_codex_content_string_is_stripped():
    """_text_from_codex_content strips a bare string content payload."""
    from yaadein.transcript import _text_from_codex_content
    assert _text_from_codex_content("  hello  ", {"input_text"}) == "hello"


def test_codex_content_skips_non_dict_and_wrong_type_blocks():
    """_text_from_codex_content ignores non-dict blocks and blocks outside text_types."""
    from yaadein.transcript import _text_from_codex_content
    blocks = ["not-a-dict", {"type": "other_type", "text": "ignored"},
              {"type": "input_text", "text": "kept"}]
    assert _text_from_codex_content(blocks, {"input_text"}) == "kept"


def test_codex_parser_skips_malformed_json_lines(tmp_path):
    """parse_codex_transcript skips lines that fail JSON decoding."""
    p = tmp_path / "codex.jsonl"
    p.write_text(
        "not json at all\n"
        + json.dumps({"type": "response_item", "payload": {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "hello"}],
        }})
    )
    assert parse_codex_transcript(p) == [Turn("user", "hello")]


def test_extractor_rejects_unknown_format_gracefully(tmp_path):
    from yaadein.extractor import Extractor

    class NeverCalledGenerator:
        def generate(self, prompt):
            raise AssertionError("must not reach the LLM")

    transcript = tmp_path / "s.jsonl"
    transcript.write_text("{}")
    extractor = Extractor(
        service=None,  # never touched: format check happens first
        generator=NeverCalledGenerator(),
        extract_log=tmp_path / ".extracted.json",
    )
    result = extractor.extract(transcript, transcript_format="kiro-sessions")
    assert result.error is not None
    assert "kiro-sessions" in result.error

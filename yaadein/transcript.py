"""Transcript parsing for the extraction pipeline: turns a harness-specific
session log into a flat list of (role, text) Turns the LLM can read, plus the
PARSERS registry mapping a config-declared format name to its parser
function, and the windowing helper that splits a transcript into pieces that
fit the LLM's context window.

Text a harness puts into the conversation (skill documents, reminders,
compaction summaries) and whole agent-to-agent sessions (Codex's safety
reviewer, spawned subagents) become turns marked `injected`: they keep their
place, so turn numbers (the extractor's bookmark) stay stable, but they are
never read, so they are never mistaken for things the user said.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

# Claude Code flags the text it injects into the user's turn (skill bodies,
# image notes, "continue" nudges, compaction summaries) and subagent traffic.
_CLAUDE_NON_USER_FLAGS = ("isMeta", "isCompactSummary", "isSidechain")
_INTERRUPT_MARKER = "[Request interrupted by user"
# Codex Desktop puts attached files before the user's words under this header.
_CODEX_FILES_HEADER = "# Files mentioned by the user"
_CODEX_REQUEST_HEADER = "## My request for Codex:"


@dataclass
class Turn:
    """One user or assistant utterance extracted from a transcript."""

    role: str  # "user" | "assistant"
    text: str
    injected: bool = False  # put there by the harness, not said by the user


def _text_from_blocks(blocks, include_tools: bool) -> str:
    """Flatten a message's content blocks into one string, keeping only text
    blocks (and, for assistant turns, a `[tool: name]` marker for tool_use blocks)."""
    parts = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = (block.get("text") or "").strip()
            if text:
                parts.append(text)
        elif block.get("type") == "tool_use" and include_tools:
            parts.append(f"[tool: {block.get('name', 'unknown')}]")
    return " ".join(parts)


def parse_transcript(path: Path) -> List[Turn]:
    """Parse a Claude Code JSONL transcript into user/assistant Turns, skipping
    malformed lines, non-message entries and harness-injected reminders (user
    text starting with "<"), and marking as injected the entries Claude Code
    flags as injected or subagent traffic, and interruption markers."""
    turns: List[Turn] = []
    for line in path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(entry, dict) or entry.get("type") not in ("user", "assistant"):
            continue
        message = entry.get("message") or {}
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        role = entry["type"]
        if isinstance(content, str):
            text = content.strip()
            if role == "user" and text.startswith("<"):
                continue  # harness-injected reminders/commands, not user speech
        elif isinstance(content, list):
            text = _text_from_blocks(content, include_tools=(role == "assistant"))
        else:
            continue
        if text:
            injected = any(entry.get(flag) for flag in _CLAUDE_NON_USER_FLAGS) or (
                role == "user" and text.startswith(("<", _INTERRUPT_MARKER))
            )
            turns.append(Turn(role, text, injected))
    return turns


def _text_from_codex_content(content, text_types: set[str]) -> str:
    """Flatten Codex message content blocks, keeping only visible text."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") not in text_types:
            continue
        text = (block.get("text") or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def parse_codex_transcript(path: Path) -> List[Turn]:
    """Parse Codex Desktop JSONL sessions into user/assistant Turns.

    Codex logs contain both structured response items and event messages, often
    duplicating user/assistant text. Use only `response_item` message payloads
    so each turn is seen once, and skip developer/system/context payloads.
    Subagent sessions (the safety reviewer, spawned helpers) are one agent
    prompting another, so all their turns are marked injected.
    """
    turns: List[Turn] = []
    agent_only = False
    for line in path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "session_meta":
            source = (entry.get("payload") or {}).get("source")
            agent_only = agent_only or (isinstance(source, dict) and "subagent" in source)
            continue
        if entry.get("type") != "response_item":
            continue
        payload = entry.get("payload") or {}
        if not isinstance(payload, dict) or payload.get("type") != "message":
            continue
        role = payload.get("role")
        if role == "user":
            text = _text_from_codex_content(payload.get("content"), {"input_text"})
            if text.startswith("<"):
                continue  # environment/developer context, not user speech
            if text.startswith(_CODEX_FILES_HEADER):
                _, found, request = text.partition(_CODEX_REQUEST_HEADER)
                if found:
                    text = request.strip()
        elif role == "assistant":
            text = _text_from_codex_content(payload.get("content"), {"output_text"})
        else:
            continue
        if text:
            turns.append(Turn(role, text, agent_only))
    return turns


def transcript_windows(turns: List[Turn], max_chars: int) -> List[Tuple[int, str]]:
    """Split turns into consecutive windows of "ROLE: text" lines, each at most
    max_chars, so a transcript of any length is read in full, one window per
    LLM call. Returns (turn_count, text) per window, in order. Injected turns
    count toward their window but are never read (a window of only injected
    turns has empty text); windows break only between turns, and a single turn
    longer than max_chars keeps its start."""
    windows: List[Tuple[int, str]] = []
    lines: List[str] = []
    count = size = 0
    for turn in turns:
        if not turn.injected:
            line = f"{turn.role.upper()}: {turn.text}"[:max_chars]
            if lines and size + 1 + len(line) > max_chars:
                windows.append((count, "\n".join(lines)))
                lines, count, size = [], 0, 0
            size += len(line) + (1 if lines else 0)
            lines.append(line)
        count += 1
    if count:
        windows.append((count, "\n".join(lines)))
    return windows


# Registry of transcript formats the extractor understands. Supporting a new
# harness = write a parser returning List[Turn], register it here, and add a
# watch source for it in config.py. Sources whose format has no parser yet
# are skipped with a warning instead of crashing.
PARSERS = {
    "claude-jsonl": parse_transcript,
    "codex-jsonl": parse_codex_transcript,
    # "kiro-sessions": parse_kiro_sessions,  # pending real Kiro session data
}


def get_parser(format_name: str):
    """Look up the parser function registered for `format_name`, or None if
    no parser exists yet for that transcript format."""
    return PARSERS.get(format_name)

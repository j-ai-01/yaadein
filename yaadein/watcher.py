"""Support for the transcript watcher (see server.py's start_transcript_watcher):
finds recently-modified transcripts across configured watch sources, decides
when each one is due for reading, and sniffs a transcript's project cwd so
extraction can be scoped correctly without the caller having to supply it.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional


def find_recent_transcripts(
    root: Path,
    active_within_seconds: int,
    now: Optional[float] = None,
    glob: str = "*/*.jsonl",
) -> List[Path]:
    """Transcripts modified recently enough to be an active (or just-ended) session."""
    if not root.exists():
        return []
    if now is None:
        now = time.time()
    cutoff = now - active_within_seconds
    return sorted(
        path for path in root.glob(glob) if path.stat().st_mtime >= cutoff
    )


class ReadingSchedule:
    """When the watcher reads a transcript: once it has been quiet for `quiet`
    seconds (a whole exchange, with its context), or once unread text has
    waited `max_wait` seconds (a session that never pauses). A failed read is
    retried only after `max_wait`, so a stubborn failure can't burn the budget.
    "Unread" means the file's size or mtime differs from the extract log's
    record of its last complete read, so nothing is hashed until it's due."""

    def __init__(self, quiet: float, max_wait: float):
        self._quiet = quiet
        self._max_wait = max_wait
        self._first_seen: Dict[str, float] = {}
        self._failed_at: Dict[str, float] = {}

    def due(self, paths: List[Path], extract_log: dict, now: float) -> List[Path]:
        """The paths to read now, in the given order."""
        due = []
        for path in paths:
            key = str(path)
            try:
                stat = path.stat()
            except OSError:
                continue
            record = extract_log.get(key)
            if isinstance(record, dict) and (record.get("size"), record.get("mtime")) == (stat.st_size, stat.st_mtime):
                self._first_seen.pop(key, None)
                continue  # nothing new since the last complete read
            if now - self._failed_at.get(key, float("-inf")) < self._max_wait:
                continue
            waited = now - self._first_seen.setdefault(key, now)
            if now - stat.st_mtime >= self._quiet or waited >= self._max_wait:
                due.append(path)
        return due

    def finished(self, path: Path, ok: bool, now: float) -> None:
        """Record a read attempt: the wait restarts, and a failure backs off."""
        key = str(path)
        self._first_seen.pop(key, None)
        if ok:
            self._failed_at.pop(key, None)
        else:
            self._failed_at[key] = now


def sniff_project_path(transcript: Path, max_lines: int = 100) -> Optional[str]:
    """Pull the session's working directory from the transcript's own entries."""
    try:
        with open(transcript) as f:
            for i, line in enumerate(f):
                if i >= max_lines:
                    break
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                if isinstance(entry, dict):
                    cwd = entry.get("cwd")
                    if isinstance(cwd, str) and cwd:
                        return cwd
                    payload = entry.get("payload")
                    if isinstance(payload, dict):
                        cwd = payload.get("cwd")
                        if isinstance(cwd, str) and cwd:
                            return cwd
    except OSError:
        return None
    return None

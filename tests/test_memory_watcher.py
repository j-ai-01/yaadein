import json
import os
import time

from yaadein.watcher import find_recent_transcripts, sniff_project_path


def make_transcript(root, project, name, age_seconds, now):
    project_dir = root / project
    project_dir.mkdir(parents=True, exist_ok=True)
    path = project_dir / name
    path.write_text("{}")
    stamp = now - age_seconds
    os.utime(path, (stamp, stamp))
    return path


def test_finds_only_recently_modified(tmp_path):
    now = time.time()
    fresh = make_transcript(tmp_path, "proj-a", "fresh.jsonl", age_seconds=60, now=now)
    make_transcript(tmp_path, "proj-a", "stale.jsonl", age_seconds=7200, now=now)
    result = find_recent_transcripts(tmp_path, active_within_seconds=600, now=now)
    assert result == [fresh]


def test_ignores_non_jsonl_and_missing_root(tmp_path):
    now = time.time()
    project_dir = tmp_path / "proj-a"
    project_dir.mkdir()
    (project_dir / "notes.txt").write_text("not a transcript")
    assert find_recent_transcripts(tmp_path, active_within_seconds=600, now=now) == []
    assert find_recent_transcripts(tmp_path / "nope", active_within_seconds=600) == []


def test_sniffs_cwd_from_transcript_entries(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(
        "not json\n"
        + json.dumps({"type": "attachment"}) + "\n"
        + json.dumps({"type": "user", "cwd": "/Users/me/workplace/repo"})
    )
    assert sniff_project_path(path) == "/Users/me/workplace/repo"


def test_sniffs_cwd_from_codex_session_meta_payload(tmp_path):
    path = tmp_path / "codex.jsonl"
    path.write_text(
        json.dumps({
            "type": "session_meta",
            "payload": {"cwd": "/Users/me/workplace/yaadein"},
        })
    )
    assert sniff_project_path(path) == "/Users/me/workplace/yaadein"


def test_sniff_returns_none_when_no_cwd(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps({"type": "user", "message": {}}))
    assert sniff_project_path(path) is None


def test_finds_recent_transcripts_using_default_now(tmp_path):
    """When now is omitted, find_recent_transcripts falls back to time.time() internally."""
    now = time.time()
    fresh = make_transcript(tmp_path, "proj-a", "fresh.jsonl", age_seconds=1, now=now)
    result = find_recent_transcripts(tmp_path, active_within_seconds=600)
    assert result == [fresh]


def test_sniff_stops_after_max_lines(tmp_path):
    """sniff_project_path gives up after max_lines without finding a cwd entry."""
    path = tmp_path / "s.jsonl"
    lines = [json.dumps({"type": "noise"}) for _ in range(5)]
    lines.append(json.dumps({"type": "user", "cwd": "/should/not/be/reached"}))
    path.write_text("\n".join(lines))
    assert sniff_project_path(path, max_lines=5) is None


def test_sniff_returns_none_on_os_error(tmp_path):
    """sniff_project_path returns None (instead of raising) if the file can't be opened."""
    missing = tmp_path / "does_not_exist.jsonl"
    assert sniff_project_path(missing) is None


from yaadein.watcher import ReadingSchedule


def touched(path, text, mtime):
    path.write_text(text)
    os.utime(path, (mtime, mtime))
    return path


def read_record(path):
    stat = path.stat()
    return {str(path): {"hash": "h", "turns": 1, "size": stat.st_size, "mtime": stat.st_mtime}}


def test_reads_a_transcript_once_it_goes_quiet(tmp_path):
    now = 1_000_000.0
    schedule = ReadingSchedule(quiet=600, max_wait=3600)
    busy = touched(tmp_path / "busy.jsonl", "x", now - 30)
    quiet = touched(tmp_path / "quiet.jsonl", "x", now - 900)
    assert schedule.due([busy, quiet], {}, now) == [quiet]


def test_already_read_transcript_is_skipped_without_hashing(tmp_path):
    now = 1_000_000.0
    path = touched(tmp_path / "s.jsonl", "x", now - 900)
    schedule = ReadingSchedule(quiet=600, max_wait=3600)
    assert schedule.due([path], read_record(path), now) == []
    touched(path, "xy", now - 700)  # grew since the read
    assert schedule.due([path], {**read_record(path), str(path): {"hash": "h", "size": 1, "mtime": now - 900}}, now) == [path]


def test_session_that_never_pauses_is_read_after_max_wait(tmp_path):
    now = 1_000_000.0
    path = touched(tmp_path / "s.jsonl", "x", now - 5)
    schedule = ReadingSchedule(quiet=600, max_wait=3600)
    assert schedule.due([path], {}, now) == []  # first seen now
    touched(path, "xy", now + 3595)
    assert schedule.due([path], {}, now + 3600) == [path]
    schedule.finished(path, ok=True, now=now + 3600)
    touched(path, "xyz", now + 3605)
    assert schedule.due([path], {}, now + 3610) == [], "the wait restarts after a read"


def test_failed_read_backs_off_instead_of_retrying_every_tick(tmp_path):
    now = 1_000_000.0
    path = touched(tmp_path / "s.jsonl", "x", now - 900)
    schedule = ReadingSchedule(quiet=600, max_wait=3600)
    assert schedule.due([path], {}, now) == [path]
    schedule.finished(path, ok=False, now=now)
    assert schedule.due([path], {}, now + 30) == []
    assert schedule.due([path], {}, now + 3600) == [path]

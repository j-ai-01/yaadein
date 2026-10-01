"""Yaadein daemon entrypoint: a FastAPI app that hosts the MCP server (SSE
transport) exposing the six memory tools, plus an HTTP `/memory/extract`
endpoint and a background transcript watcher that drive automatic extraction.
"""

import asyncio
import faulthandler
import json
import logging
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_ANONYMIZED_TELEMETRY"] = "false"

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse
from mcp import types
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from pydantic import BaseModel

from config import (
    MEMORY_DIR,
    MEMORY_EXTRACT_LOG,
    MEMORY_GOALS_LOG,
    MEMORY_PROFILE_CHECK_SECONDS,
    MEMORY_REPORTS_DIR,
    MEMORY_WATCH_INTERVAL_SECONDS,
    MEMORY_WATCH_LOOKBACK_SECONDS,
    MEMORY_WATCH_MAX_WAIT_SECONDS,
    MEMORY_WATCH_QUIET_SECONDS,
    MEMORY_WATCH_SOURCES,
    SERVER_HOST,
    SERVER_PORT,
)
from yaadein.mcp_tools import handle_memory_tool, is_memory_tool, memory_tool_definitions
from yaadein.service import get_memory_service
from yaadein.transcript import get_parser
from yaadein.watcher import ReadingSchedule, find_recent_transcripts, sniff_project_path
from utils.file_hash import file_hash
from utils.ingest_tracker import load_ingested, save_ingested

app = FastAPI(title="Yaadein")

# Diagnosing a hang: `kill -USR1 <pid>` writes every thread's stack to the log.
faulthandler.register(signal.SIGUSR1, all_threads=True)

# The background loops (reading transcripts, the daily profile page). Their
# last activity is reported by /health, so a loop that stops is visible: J.ai
# shows memory as not learning when the watcher goes quiet.
_loop_state: dict = {}
_background: set = set()  # asyncio only holds weak references to tasks
_workers: dict = {}
# Each pass reads a transcript for at most READ_BUDGET_SECONDS, stopping
# between windows (the next pass continues), so one huge transcript can't hold
# the reader for hours while short chats wait. The job limits are safety nets
# above that: a window's model call can take ~10 minutes with retries, and a
# profile build ~30.
READ_BUDGET_SECONDS = 10 * 60
JOB_LIMIT_SECONDS = {"watcher": 22 * 60, "profile": 40 * 60}


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _supervise(name: str, loop_body) -> None:
    """Run the async `loop_body` forever as a background task. If it crashes,
    the error is logged and it restarts 30s later, instead of silently ending."""
    log = logging.getLogger(__name__)

    async def run():
        while True:
            try:
                await loop_body()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("%s loop crashed; restarting in 30s", name)
                _loop_state.setdefault(name, {})["last_crash_at"] = _now()
            await asyncio.sleep(30)

    task = asyncio.create_task(run())
    _background.add(task)
    task.add_done_callback(_background.discard)


async def _in_worker(name: str, fn, *args):
    """Run the blocking `fn` on this loop's own worker thread, giving up after
    JOB_LIMIT_SECONDS[name]. A job that times out keeps its thread and the loop
    gets a fresh one, so one hung job can't stop every later one."""
    if name not in _workers:
        _workers[name] = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
    job = asyncio.get_running_loop().run_in_executor(_workers[name], fn, *args)
    try:
        return await asyncio.wait_for(job, JOB_LIMIT_SECONDS.get(name, 30 * 60))
    except asyncio.TimeoutError:
        _workers.pop(name).shutdown(wait=False)
        raise


@app.on_event("startup")
async def start_transcript_watcher():
    """Background extraction: read each transcript once it goes quiet (see
    watcher.ReadingSchedule), looking back far enough to survive sleep.

    Safe because extraction is idempotent per content hash and near-duplicate
    facts reinforce instead of duplicating. Complements the SessionEnd hook,
    which still gives the immediate final pass when a session closes.
    """
    if MEMORY_WATCH_INTERVAL_SECONDS <= 0:
        return

    log = logging.getLogger(__name__)
    active_sources = []
    for source in MEMORY_WATCH_SOURCES:
        if get_parser(source["format"]) is None:
            log.warning(
                "watch source %s (%s) skipped: no parser for format '%s' yet",
                source["harness"], source["root"], source["format"],
            )
            continue
        active_sources.append(source)
    log.info(
        "transcript watcher: every %ss, reading after %ss quiet (at most %ss wait), sources: %s",
        MEMORY_WATCH_INTERVAL_SECONDS, MEMORY_WATCH_QUIET_SECONDS, MEMORY_WATCH_MAX_WAIT_SECONDS,
        ", ".join(s["harness"] for s in active_sources) or "none",
    )
    if not active_sources:
        return

    schedule = ReadingSchedule(MEMORY_WATCH_QUIET_SECONDS, MEMORY_WATCH_MAX_WAIT_SECONDS)

    async def watch_loop():
        state = _loop_state.setdefault("watcher", {})
        while True:
            await asyncio.sleep(MEMORY_WATCH_INTERVAL_SECONDS)
            state["last_cycle_at"] = _now()
            try:
                extract_log = load_ingested(MEMORY_EXTRACT_LOG)
            except Exception:
                log.exception("watcher could not read the extract log")
                continue
            for source in active_sources:
                try:
                    recent = find_recent_transcripts(
                        Path(source["root"]),
                        MEMORY_WATCH_LOOKBACK_SECONDS,
                        glob=source["glob"],
                    )
                    # Smallest first: a short chat shouldn't wait behind a huge session.
                    due = sorted(schedule.due(recent, extract_log, time.time()), key=_size)
                    for transcript in due:
                        state["reading"], state["reading_since"] = transcript.name, _now()
                        try:
                            result = await _in_worker(
                                "watcher",
                                _run_extraction,
                                str(transcript),
                                sniff_project_path(transcript),
                                transcript.stem,
                                source["harness"],
                                source["format"],
                                time.monotonic() + READ_BUDGET_SECONDS,
                            )
                        except asyncio.TimeoutError:
                            log.warning("reading %s took over %ss; skipped for now", transcript, JOB_LIMIT_SECONDS["watcher"])
                            result = None
                        state.pop("reading", None)
                        state.pop("reading_since", None)
                        state["last_read_at"] = _now()
                        schedule.finished(
                            transcript, result is not None and not result.error, time.time()
                        )
                except Exception:
                    log.exception(
                        "watcher cycle failed for source %s", source["harness"]
                    )

    _supervise("watcher", watch_loop)


@app.get("/health")
async def health():
    """Liveness check for the daemon, with when each background loop last ran
    (UTC), so a caller can tell the service is up but not learning."""
    return {"status": "ok", "loops": _loop_state}


class ExtractRequest(BaseModel):
    """Body for POST /memory/extract: identifies a transcript to mine and how to parse it."""

    transcript_path: str
    project_path: Optional[str] = None
    session_id: Optional[str] = None
    harness: str = "claude-code"
    format: str = "claude-jsonl"


def _run_extraction(
    transcript_path: str,
    project_path: Optional[str],
    session_id: Optional[str],
    harness: str,
    transcript_format: str = "claude-jsonl",
    stop_at: Optional[float] = None,
):
    """Run the extraction pipeline for one transcript, log the outcome and
    return its ExtractionResult (None if it raised).

    Meant to be invoked off the request path (background task or watcher loop);
    swallows and logs all exceptions so a bad transcript never crashes the caller.
    """
    from yaadein.extractor import build_extractor

    log = logging.getLogger(__name__)
    try:
        result = build_extractor().extract(
            Path(transcript_path),
            source_harness=harness,
            project_path=project_path,
            session_id=session_id,
            transcript_format=transcript_format,
            stop_at=stop_at,
        )
        level = logging.WARNING if result.error else logging.INFO
        log.log(
            level,
            "extraction for %s: %d written, %d reinforced, error=%s%s",
            transcript_path, len(result.written), len(result.reinforced), result.error,
            " (read part of it; the next pass continues)" if result.partial else "",
        )
        return result
    except Exception:
        log.exception("memory extraction failed for %s", transcript_path)
        return None


# One long maintenance job at a time: goal backfill, tidy or a profile build.
_maintenance = threading.Lock()


def _run_goal_backfill(days: int) -> None:
    """Search every watched transcript changed in the last `days` days for
    goals (Extractor.find_goals), one at a time. Transcripts already searched
    at their current content are skipped, so a re-run only costs what changed;
    failures are logged and audited, and retried by the next run."""
    from yaadein.extractor import build_extractor

    log = logging.getLogger(__name__)
    if not _maintenance.acquire(blocking=False):
        log.warning("goal backfill not started: another maintenance job is running")
        return
    try:
        extractor = build_extractor()
        done = load_ingested(MEMORY_GOALS_LOG)
        todo = []
        for source in MEMORY_WATCH_SOURCES:
            if get_parser(source["format"]) is None:
                continue
            for path in find_recent_transcripts(Path(source["root"]), days * 86400, glob=source["glob"]):
                digest = file_hash(path)
                if done.get(str(path)) != digest:
                    todo.append((path, digest, source))

        def search(item):
            path, _, source = item
            return extractor.find_goals(
                path, source["harness"], sniff_project_path(path), path.stem, source["format"],
            )

        written = failed = 0
        # A few transcripts at a time: each model call takes about a minute.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for (path, digest, _), result in zip(todo, pool.map(search, todo)):
                written += len(result.written)
                if result.error:
                    failed += 1
                    log.warning("goal backfill failed for %s: %s", path, result.error)
                    continue
                done[str(path)] = digest
                save_ingested(done, MEMORY_GOALS_LOG)
        log.info("goal backfill done: %d transcripts searched, %d goals saved, %d failed", len(todo), written, failed)
    except Exception:
        log.exception("goal backfill stopped")
    finally:
        _maintenance.release()


def _run_tidy(apply: bool, report_name: Optional[str] = None) -> None:
    """Review every active memory for duplicates and noise (yaadein/tidy.py)
    and write the report to MEMORY_REPORTS_DIR; or, given a dry-run report's
    name, apply exactly the changes it lists."""
    from datetime import datetime

    from yaadein.llm import build_generator
    from yaadein.tidy import apply_report, tidy

    log = logging.getLogger(__name__)
    if not _maintenance.acquire(blocking=False):
        log.warning("tidy not started: another maintenance job is running")
        return
    try:
        if report_name:
            report = json.loads((MEMORY_REPORTS_DIR / report_name).read_text())
            done = apply_report(get_memory_service(), report, report_name)
            log.info("tidy report %s applied: %s", report_name, done)
            return
        report = tidy(get_memory_service(), build_generator(), apply)
        MEMORY_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = MEMORY_REPORTS_DIR / f"tidy-{datetime.now():%Y%m%d-%H%M%S}{'' if apply else '-dry-run'}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        log.info(
            "tidy %s: %d memories in %d batches (%d failed), %d merged, %d archived, $%.4f; report %s",
            "applied" if apply else "dry run", report["memories"], report["batches"],
            report["failed_batches"], len(report["merged"]), len(report["archived"]),
            report["cost_usd"], path,
        )
    except Exception:
        log.exception("tidy stopped")
    finally:
        _maintenance.release()


def _run_profile_build(only_if_due: bool = False) -> None:
    """Build a new profile page (yaadein/profile.py); with only_if_due, only
    when the daily rebuild is due."""
    from datetime import datetime, timezone

    from yaadein import profile
    from yaadein.llm import build_generator

    log = logging.getLogger(__name__)
    if not _maintenance.acquire(blocking=False):
        log.info("profile build skipped: another maintenance job is running")
        return
    try:
        service = get_memory_service()
        if only_if_due and not profile.is_due(
            service.latest_profile(), service.last_change(), datetime.now(timezone.utc)
        ):
            return
        page = profile.build(
            service,
            build_generator(profile.OUTPUT_TOKENS, profile.TIMEOUT_SECONDS, profile.REASONING_TOKENS),
        )
        log.info("profile page %s built from %d memories", page["id"], page["memory_count"])
    except Exception:
        log.exception("profile build failed")
    finally:
        _maintenance.release()


@app.post("/memory/tidy")
async def memory_tidy(background_tasks: BackgroundTasks, apply: bool = False, report: Optional[str] = None):
    """Queue a review of every active memory that merges duplicates and
    archives noise (reversibly, audited). apply=false (the default) only
    writes a report of what it would do; report=<a dry-run report's file
    name> applies exactly that report's changes, with no new review."""
    if report is not None:
        if Path(report).name != report or not (MEMORY_REPORTS_DIR / report).is_file():
            return JSONResponse(status_code=404, content={"error": f"no tidy report named {report!r}"})
        background_tasks.add_task(_run_tidy, True, report)
        return {"status": "queued", "report": report}
    background_tasks.add_task(_run_tidy, apply)
    return {"status": "queued", "apply": apply}


_NOTE_FIELDS = ("id", "content", "evidence", "said_by", "category", "status", "created_at",
                "source_harness", "source_session", "superseded_by")


@app.get("/memory/profile")
async def memory_profile():
    """The latest profile page: Markdown content, the memory id behind each
    [n] citation, and each cited memory's details (what it says, the quote,
    who said it, when, and whether it has since been retired)."""
    service = get_memory_service()
    page = service.latest_profile()
    if page is None:
        return JSONResponse(status_code=404, content={"error": "no profile page yet"})
    notes = {}
    for number, memory_id in page["sources"].items():
        memory = service.get(memory_id)
        if memory is not None:
            notes[number] = {field: getattr(memory, field) for field in _NOTE_FIELDS}
    return {**page, "notes": notes}


@app.post("/memory/{memory_id}/wrong")
async def memory_wrong(memory_id: str):
    """The user says this memory is not true: archive it (reversible,
    audited), so recall and the next profile page leave it out."""
    service = get_memory_service()
    memory = service.get(memory_id)
    if memory is None:
        return JSONResponse(status_code=404, content={"error": f"no memory {memory_id}"})
    if memory.status != "archived":
        service.archive(memory_id, "marked not true by the user")
    return {"id": memory_id, "status": "archived"}


class RulesBody(BaseModel):
    name: str = ""
    rules: str = ""


@app.get("/rules")
async def get_rules():
    """The user's own name and rules. Yaadein is the only place they're kept;
    every harness gets them in memory_briefing."""
    return get_memory_service().rules()


@app.put("/rules")
async def put_rules(body: RulesBody):
    """Replace the user's name and rules (J.ai's Memory page edits them here)."""
    return get_memory_service().save_rules(body.name, body.rules)


@app.post("/memory/profile/rebuild")
async def memory_profile_rebuild(background_tasks: BackgroundTasks):
    """Queue a profile page build now, without waiting for the daily one."""
    background_tasks.add_task(_run_profile_build)
    return {"status": "queued"}


@app.on_event("startup")
async def start_profile_schedule():
    """Check hourly whether the profile page is due its daily rebuild."""
    if MEMORY_PROFILE_CHECK_SECONDS <= 0:
        return

    async def profile_loop():
        state = _loop_state.setdefault("profile", {})
        while True:
            await asyncio.sleep(MEMORY_PROFILE_CHECK_SECONDS)
            state["last_check_at"] = _now()
            try:
                await _in_worker("profile", _run_profile_build, True)
            except asyncio.TimeoutError:
                logging.getLogger(__name__).warning("profile page build took over %ss; skipped", JOB_LIMIT_SECONDS["profile"])

    _supervise("profile", profile_loop)


@app.post("/memory/goals/backfill")
async def memory_goals_backfill(background_tasks: BackgroundTasks, days: int = 365):
    """Queue a search for goals across transcripts changed in the last `days`
    days (for conversations read before goals were remembered). Returns at
    once; progress is in the log and every pass in the audit log."""
    background_tasks.add_task(_run_goal_backfill, days)
    return {"status": "queued", "days": days}


@app.post("/memory/extract")
async def memory_extract(req: ExtractRequest, background_tasks: BackgroundTasks):
    """Queue extraction for a transcript (called by the SessionEnd hook or manually).

    Returns immediately with status "queued"; the actual extraction runs in a
    background task via `_run_extraction`.
    """
    path = Path(req.transcript_path).expanduser().resolve()
    if not path.exists():
        return JSONResponse(
            status_code=404,
            content={"error": f"Transcript not found: {req.transcript_path}"},
        )
    background_tasks.add_task(
        _run_extraction, str(path), req.project_path, req.session_id,
        req.harness, req.format,
    )
    return {"status": "queued", "transcript": str(path)}


server = Server("yaadein")
sse = SseServerTransport("/messages")


@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """MCP tool discovery: advertise the six memory tools to connecting agents."""
    return memory_tool_definitions()


@server.call_tool()
async def handle_call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    """MCP tool dispatch: route a tool call to the memory service, lazily
    initializing it so a missing dependency (e.g. Ollama down) surfaces as a
    tool error rather than a startup crash."""
    if is_memory_tool(name):
        try:
            service = get_memory_service()
        except Exception as e:
            return [types.TextContent(
                type="text",
                text=json.dumps({"error": f"Memory service unavailable: {e}"}),
            )]
        result = handle_memory_tool(name, arguments or {}, service)
        return [types.TextContent(type="text", text=result)]
    return [types.TextContent(type="text", text=json.dumps({"error": f"Unknown tool: {name}"}))]


@app.get("/sse")
async def handle_sse(request: Request):
    """MCP-over-SSE entrypoint: opens the event stream agents connect to and
    hands it off to the MCP server's protocol loop."""
    async with sse.connect_sse(request.scope, request.receive, request._send) as streams:
        await server.run(
            streams[0],
            streams[1],
            server.create_initialization_options(),
        )


# Mounted as a raw ASGI app: handle_post_message sends its own HTTP response,
# so it must own the connection — a FastAPI route here double-sends and kills
# the MCP handshake (RuntimeError: response already completed).
app.mount("/messages", sse.handle_post_message)


def _hold_single_instance_lock():
    """Exit unless this is the only daemon on this data folder: two would both
    write the SQLite store and the Chroma index (a daemon finishing a long job
    during a graceful shutdown has already closed its port, so the port alone
    can't tell). The OS releases the lock when the process ends, however it ends."""
    import fcntl

    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    handle = open(MEMORY_DIR / ".daemon.lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another Yaadein daemon is using {MEMORY_DIR}; not starting a second one")
    return handle  # held open for the life of the process


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _instance_lock = _hold_single_instance_lock()
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)

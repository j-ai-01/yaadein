"""Yaadein daemon entrypoint: a FastAPI app that hosts the MCP server (SSE
transport) exposing the six memory tools, plus an HTTP `/memory/extract`
endpoint and a background transcript watcher that drive automatic extraction.
"""

import asyncio
import json
import logging
import os
import threading
import time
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
    MEMORY_EXTRACT_LOG,
    MEMORY_GOALS_LOG,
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
        while True:
            await asyncio.sleep(MEMORY_WATCH_INTERVAL_SECONDS)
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
                    for transcript in schedule.due(recent, extract_log, time.time()):
                        result = await asyncio.to_thread(
                            _run_extraction,
                            str(transcript),
                            sniff_project_path(transcript),
                            transcript.stem,
                            source["harness"],
                            source["format"],
                        )
                        schedule.finished(
                            transcript, result is not None and not result.error, time.time()
                        )
                except Exception:
                    log.exception(
                        "watcher cycle failed for source %s", source["harness"]
                    )

    asyncio.create_task(watch_loop())


@app.get("/health")
async def health():
    """Liveness check for the daemon."""
    return {"status": "ok"}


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
        )
        level = logging.WARNING if result.error else logging.INFO
        log.log(
            level,
            "extraction for %s: %d written, %d reinforced, error=%s",
            transcript_path, len(result.written), len(result.reinforced), result.error,
        )
        return result
    except Exception:
        log.exception("memory extraction failed for %s", transcript_path)
        return None


_goal_backfill = threading.Lock()


def _run_goal_backfill(days: int) -> None:
    """Search every watched transcript changed in the last `days` days for
    goals (Extractor.find_goals), one at a time. Transcripts already searched
    at their current content are skipped, so a re-run only costs what changed;
    failures are logged and audited, and retried by the next run."""
    from yaadein.extractor import build_extractor

    log = logging.getLogger(__name__)
    if not _goal_backfill.acquire(blocking=False):
        log.warning("goal backfill already running; request ignored")
        return
    try:
        extractor = build_extractor()
        done = load_ingested(MEMORY_GOALS_LOG)
        written = searched = failed = 0
        for source in MEMORY_WATCH_SOURCES:
            if get_parser(source["format"]) is None:
                continue
            for path in find_recent_transcripts(Path(source["root"]), days * 86400, glob=source["glob"]):
                digest = file_hash(path)
                if done.get(str(path)) == digest:
                    continue
                result = extractor.find_goals(
                    path, source["harness"], sniff_project_path(path), path.stem, source["format"],
                )
                searched += 1
                written += len(result.written)
                if result.error:
                    failed += 1
                    log.warning("goal backfill failed for %s: %s", path, result.error)
                    continue
                done[str(path)] = digest
                save_ingested(done, MEMORY_GOALS_LOG)
        log.info("goal backfill done: %d transcripts searched, %d goals saved, %d failed", searched, written, failed)
    except Exception:
        log.exception("goal backfill stopped")
    finally:
        _goal_backfill.release()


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


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)

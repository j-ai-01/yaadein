"""Central configuration for the Yaadein daemon: server, models, storage paths,
and extraction-pipeline knobs.

Every setting has a hardcoded default here and can be overridden without code
changes by exporting an environment variable named `YAADEIN_<NAME>` (e.g.
`YAADEIN_PORT=9000`, `YAADEIN_CONFIDENCE_FLOOR=0.7`). This lets deployments
tune behavior (ports, model choice, extraction thresholds, watch sources)
purely through the environment.
"""

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent


def _env(name: str, default: str) -> str:
    """Read `YAADEIN_<name>` from the environment, falling back to `default`."""
    return os.environ.get(f"YAADEIN_{name}", default)


def _env_int(name: str, default: int) -> int:
    """Read `YAADEIN_<name>` from the environment as an int, falling back to `default`."""
    return int(os.environ.get(f"YAADEIN_{name}", str(default)))


def _env_float(name: str, default: float) -> float:
    """Read `YAADEIN_<name>` from the environment as a float, falling back to `default`."""
    return float(os.environ.get(f"YAADEIN_{name}", str(default)))


# ── Server ────────────────────────────────────────────────
SERVER_HOST = _env("HOST", "127.0.0.1")
SERVER_PORT = _env_int("PORT", 8899)

# ── Local models (Ollama) ─────────────────────────────────
# Embeddings always run locally. LLM_MODEL is only used when LLM_PROVIDER is "ollama".
OLLAMA_BASE_URL = _env("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = _env("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = _env("LLM_MODEL", "gemma4")

# ── Extraction LLM ────────────────────────────────────────
# "openrouter": hosted models, nothing loaded on this machine. The default
#   whenever an OpenRouter key is available (YAADEIN_OPENROUTER_API_KEY, or the
#   standard OPENROUTER_API_KEY).
# "ollama": LLM_MODEL on the local Ollama server (several GB of RAM while loaded).
OPENROUTER_API_KEY = os.environ.get("YAADEIN_OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")
LLM_PROVIDER = _env("LLM_PROVIDER", "openrouter" if OPENROUTER_API_KEY else "ollama")
OPENROUTER_BASE_URL = _env("OPENROUTER_URL", "https://openrouter.ai/api/v1")
# Tried in order; OpenRouter moves to the next one when a model is down or
# rate-limited. Picked by a side-by-side test on real transcripts: Qwen found the
# most durable facts, Gemma 4 is the fast backup.
OPENROUTER_MODELS = [
    model.strip()
    for model in _env("OPENROUTER_MODELS", "qwen/qwen3.7-flash,google/gemma-4-26b-a4b-it").split(",")
    if model.strip()
]
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT", 180.0)
# Hard monthly cap on hosted-model spend, in US dollars. Once reached, extraction
# pauses (transcripts are retried later, nothing is lost) until the next month.
LLM_MONTHLY_BUDGET_USD = _env_float("LLM_MONTHLY_BUDGET_USD", 2.0)

# ── Memory store ──────────────────────────────────────────
MEMORY_DIR = Path(_env("DATA_DIR", str(BASE_DIR / "memory_store")))
MEMORY_DB_PATH = MEMORY_DIR / "memories.db"
MEMORY_CHROMA_DIR = MEMORY_DIR / "chroma_db"
MEMORY_COLLECTION = "yaadein_memories"
MEMORY_TOP_K = _env_int("TOP_K", 5)
MEMORY_KEYWORD_BONUS = 0.1
MEMORY_BRIEFING_LIMITS = {"goals": 5, "facts": 10, "decisions": 5, "gotchas": 5, "conversations": 3}

# ── Episodic memory (v2) ──────────────────────────────────
MEMORY_EPISODE_COLLECTION = "yaadein_episodes"
MEMORY_EPISODE_EXCERPT_MAX_CHARS = _env_int("EPISODE_EXCERPT_MAX_CHARS", 6000)
MEMORY_EPISODE_RECENCY_WEIGHT = _env_float("EPISODE_RECENCY_WEIGHT", 0.15)
MEMORY_EPISODE_RECENCY_HALFLIFE_DAYS = _env_float("EPISODE_RECENCY_HALFLIFE_DAYS", 7.0)

# ── Extraction pipeline ───────────────────────────────────
# Most memories kept from one window of transcript (see TRANSCRIPT_MAX_CHARS);
# a guard against a runaway model, not a quality filter: real 16k-character
# windows yield up to ~10 grounded facts.
MEMORY_MAX_PER_SESSION = _env_int("MAX_PER_SESSION", 12)
MEMORY_CONFIDENCE_FLOOR = _env_float("CONFIDENCE_FLOOR", 0.6)
MEMORY_REINFORCE_THRESHOLD = _env_float("REINFORCE_THRESHOLD", 0.85)
# New transcript text is read in full, in windows of at most this many
# characters: one model call (plus one summary) and one episode per window.
# 16k fits a local 8192-token model with room for the prompt (code-heavy text
# runs ~3 chars/token), and keeps each hosted call small enough to read closely.
MEMORY_TRANSCRIPT_MAX_CHARS = _env_int("TRANSCRIPT_MAX_CHARS", 16000)
MEMORY_EXTRACT_LOG = MEMORY_DIR / ".extracted.json"
# Transcripts already searched for goals (path -> content hash), see POST /memory/goals/backfill.
MEMORY_GOALS_LOG = MEMORY_DIR / ".goals_backfill.json"
# Tidy reports (what was merged and archived, and why), see POST /memory/tidy.
MEMORY_REPORTS_DIR = MEMORY_DIR / "reports"
# How often the daemon checks whether the profile page is due for its daily
# rebuild (see yaadein/profile.py). 0 turns automatic rebuilds off.
MEMORY_PROFILE_CHECK_SECONDS = _env_int("PROFILE_CHECK_INTERVAL", 3600)
MEMORY_LLM_SPEND_LOG = MEMORY_DIR / ".llm_spend.json"

# ── Transcript watcher ────────────────────────────────────
# Every WATCH_INTERVAL seconds, look at transcripts changed in the last
# WATCH_LOOKBACK seconds (7 days, so nothing is lost while the Mac sleeps) and
# read one once it has been quiet for WATCH_QUIET seconds: a whole exchange at
# a time, with its context. A session that never pauses is still read once its
# unread text has waited WATCH_MAX_WAIT seconds; a failed read retries after
# the same wait. Set YAADEIN_WATCH_INTERVAL=0 to disable the watcher entirely.
MEMORY_WATCH_INTERVAL_SECONDS = _env_int("WATCH_INTERVAL", 30)
MEMORY_WATCH_LOOKBACK_SECONDS = _env_int("WATCH_LOOKBACK", 7 * 24 * 3600)
MEMORY_WATCH_QUIET_SECONDS = _env_int("WATCH_QUIET", 600)
MEMORY_WATCH_MAX_WAIT_SECONDS = _env_int("WATCH_MAX_WAIT", 3600)

# Each source: where a harness keeps transcripts, how to find them (glob),
# what to label memories with (harness), and which parser understands them
# (format — must exist in yaadein.transcript.PARSERS, else the source is
# skipped with a warning until a parser is contributed).
# Override the whole list with YAADEIN_WATCH_SOURCES='[{...}, ...]' (JSON).
#
# J.ai writes one transcript per chat session (chat-<session id>.jsonl) and per
# agent run (run-<run id>.jsonl), so each memory's source_session names the exact
# chat or run it came from. By default J.ai sits next to this checkout; point
# YAADEIN_JAI_TRANSCRIPTS at its data/yaadein-sync folder if it lives elsewhere.
JAI_TRANSCRIPTS_DIR = _env("JAI_TRANSCRIPTS", str(BASE_DIR.parent / "Assistant" / "data" / "yaadein-sync"))
_DEFAULT_WATCH_SOURCES = [
    {
        "root": JAI_TRANSCRIPTS_DIR,
        "glob": "chat-*.jsonl",
        "harness": "jai-chat",
        "format": "codex-jsonl",
    },
    {
        "root": JAI_TRANSCRIPTS_DIR,
        "glob": "run-*.jsonl",
        "harness": "jai-run",
        "format": "codex-jsonl",
    },
    {
        "root": str(Path.home() / ".claude" / "projects"),
        "glob": "*/*.jsonl",
        "harness": "claude-code",
        "format": "claude-jsonl",
    },
    {
        "root": str(Path.home() / ".codex" / "sessions"),
        "glob": "*/*/*/*.jsonl",
        "harness": "codex",
        "format": "codex-jsonl",
    },
    {
        "root": str(
            Path.home() / "Library" / "Application Support" / "Kiro"
            / "User" / "globalStorage" / "kiro.kiroagent" / "sessions"
        ),
        "glob": "*.json",
        "harness": "kiro",
        "format": "kiro-sessions",  # parser pending — source auto-activates once added
    },
]
MEMORY_WATCH_SOURCES = (
    json.loads(os.environ["YAADEIN_WATCH_SOURCES"])
    if "YAADEIN_WATCH_SOURCES" in os.environ
    else _DEFAULT_WATCH_SOURCES
)

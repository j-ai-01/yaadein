# Yaadein (यादें)

**One shared, persistent memory for all your AI agents — that fills itself.**

Every agent session starts as a goldfish: you explain your preferences to
Claude Code today, repeat them to Cursor tomorrow, and again next week when
the session resets. Yaadein is a local-first memory daemon that fixes that.
Any MCP-speaking agent connects to it and gets one brain: facts saved from
one agent are known to every other, and finished sessions are automatically
mined for durable memories. Memories live only on your machine (SQLite +
Chroma, with local Ollama embeddings). Mining transcripts takes an LLM: by
default a cheap hosted model through OpenRouter, sent only redacted text and
routed only to providers that neither store nor train on it. Or keep
everything local with `YAADEIN_LLM_PROVIDER=ollama`.

*Yaadein* is Hindi for "memories."

---

## How it works

```
   Claude Code ─┐                        ┌─ SQLite (source of truth:
   Cursor ──────┼── MCP (SSE) ──► YAADEIN │  scopes, provenance, audit log)
   any agent ───┘                DAEMON  ├─ Chroma (semantic search index)
                                    ▲    └─ Lifecycle (dedup-lite today,
   session transcripts ─────────────┘       promote/decay in Plan 3)
   (SessionEnd hook → /memory/extract)
```

Two doors into the memory:

1. **Agents read & write directly** via six MCP tools (see [Tools](#the-six-tools)).
2. **Auto-extraction:** when a session ends, its transcript runs through a
   five-stage pipeline — parse → **redact secrets** → distill with an
   LLM → quality-gate → write as `proposed` with full provenance.

Since v2, every extraction pass also records an **episode** — a write-once
conversation record: a name-preserving summary (searchable by meaning), a
redacted verbatim excerpt (episodes never go blind, even if the transcript
is deleted), a transcript pointer, and links to the facts born in that pass.
**Facts for speed, episodes for story, transcript pointers for ground
truth** — and the briefing includes "recently discussed."

---

## Complete setup — every step

### Step 0: Prerequisites

| Requirement | Check | Install if missing |
|---|---|---|
| Python 3.10+ | `python3 --version` | `brew install python@3.11` |
| Ollama | `ollama --version` | https://ollama.com (or `brew install ollama`) |
| jq (for the hook) | `which jq` | `brew install jq` (preinstalled on recent macOS) |

Start Ollama and pull the embedding model (it's small, about 0.3 GB of RAM):

```bash
ollama serve &                  # skip if the Ollama app already runs
ollama pull nomic-embed-text    # embeddings (semantic search)
```

For the extraction LLM, either set an [OpenRouter](https://openrouter.ai) key
(the default, nothing loaded locally, about $1 a month for heavy daily use, capped by
`YAADEIN_LLM_MONTHLY_BUDGET_USD`):

```bash
export OPENROUTER_API_KEY=sk-or-v1-...
```

or run it locally instead (needs about 4 GB of RAM while loaded):

```bash
ollama pull gemma4
export YAADEIN_LLM_PROVIDER=ollama
```

Verify Ollama is answering:

```bash
curl -s http://localhost:11434/api/tags | head -c 100   # should print JSON
```

### Step 1: Install Yaadein

```bash
cd ~/workplace/yaadein          # or wherever you cloned it
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

### Step 2: Start the daemon

```bash
./venv/bin/python server.py
```

You should see uvicorn report `Uvicorn running on http://127.0.0.1:8899`.
Leave it running (or background it: `./venv/bin/python server.py > yaadein.log 2>&1 &`).

Verify it's alive:

```bash
curl -s http://127.0.0.1:8899/health     # → {"status":"ok"}
```

> **After every reboot** the daemon must be started again. To make it
> automatic on macOS, create a `launchd` agent — or just alias it:
> `alias yaadein-up='cd ~/workplace/yaadein && ./venv/bin/python server.py > yaadein.log 2>&1 &'`

### Step 3: Connect your agents (one-time)

**Claude Code** — register at *user scope* so memory follows you into every
project (the default scope binds it to only the current directory — not what
you want):

```bash
claude mcp add --scope user --transport sse yaadein http://127.0.0.1:8899/sse
claude mcp list      # → yaadein: ... ✓ Connected
```

**Cursor / other MCP clients:** add an SSE MCP server with URL
`http://127.0.0.1:8899/sse` in their MCP settings.

**Kiro:** add to `~/.kiro/settings/mcp.json` (the `mcp-remote` bridge covers
Kiro builds that only speak stdio servers; needs node/npx):

```json
{
  "mcpServers": {
    "yaadein": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://127.0.0.1:8899/sse"],
      "disabled": false,
      "autoApprove": ["recall_memory", "memory_briefing"]
    }
  }
}
```

Kiro then shares the same brain (all six tools). Auto-*mining* of Kiro
sessions additionally needs a `kiro-sessions` transcript parser — see
[Configuration](#configuration).

> ⚠️ **Tools load at session start.** A session that was already open when
> you registered the server will NOT have the memory tools — open a new one.

### Step 4: Enable auto-extraction (one-time)

Add the SessionEnd hook to `~/.claude/settings.json`. If the file already
has content, merge — don't overwrite. The result must contain:

```json
{
  "hooks": {
    "SessionEnd": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "jq -c '{transcript_path, session_id, project_path: .cwd}' | curl -s -m 5 -X POST http://127.0.0.1:8899/memory/extract -H 'Content-Type: application/json' -d @- >/dev/null || true"
          }
        ]
      }
    ]
  }
}
```

The `|| true` and `-m 5` matter: if the daemon is down, your session still
closes instantly and nothing breaks — that transcript is simply skipped
(you can mine it later, see [Manual extraction](#manual-extraction)).

### Step 5: Verify the whole loop

1. Open a **new** Claude Code session anywhere and say:
   *"remember that I prefer detailed commit messages"*
   → the agent should call the `remember` tool.
2. Check it landed:
   ```bash
   sqlite3 ~/workplace/yaadein/memory_store/memories.db \
     "SELECT content, status FROM memories;"
   ```
3. Open a session in a *different* project and ask:
   *"what do you know about my preferences?"*
   → the agent should call `recall_memory` and know it. One brain. ✓

> **`memory_store/` doesn't exist?** That's normal on a fresh install — the
> store is created lazily when the first memory is written. Empty brain,
> no folder.

---

## Using it day to day

### The six tools

| Tool | Who typically triggers it | What it does |
|---|---|---|
| `remember` | you ("remember this") or the agent when you state a clear preference/decision | Save a durable fact — lands `confirmed` |
| `recall_memory` | the agent, whenever your question touches preferences or project knowledge | Semantic search, ranked; `project_path` adds project scope |
| `memory_briefing` | agent at session start | Digest: goals, top facts, recent decisions, gotchas, conflicts, recently discussed |
| `forget_memory` | you, essentially always | Permanent delete (audit-logged) |
| `recall_conversations` | the agent, when you refer to a past discussion | Search episode summaries by meaning, recency-weighted |
| `read_conversation` | the agent, after recall_conversations | One episode's summary + verbatim (redacted) excerpt + linked facts |

**Scopes:** memories are user-wide (`"*"`) or bound to a project — keyed by
git remote URL (fallback: repo root path), so the same repo is recognized
from any checkout. Recall always returns your user-wide memories plus the
current project's; other projects' memories stay invisible.

### What auto-extraction keeps (and rejects)

Kept: preferences, **goals** (what you're working toward, with deadlines or
budgets), decisions **with reasons**, environment facts, gotchas. Each one
records **who said it** (`said_by`): `user` when you said it or explicitly
agreed, `assistant` when only the AI suggested it. If you later say what the
AI had suggested, the memory becomes yours.
Rejected: session-local trivia, anything derivable from the code, vague
observations, anything whose evidence quote isn't in the transcript word for
word (hallucination guard; case, punctuation and Markdown are ignored, and a
quote shortened with "..." counts when every piece appears in order), and
anything past the budget of 12 per window. Every rejection is logged with its
reason (see [Inspecting the brain](#inspecting-the-brain)). Everything extracted lands as
**`proposed`** (labeled unconfirmed) with the evidence quote and source
session id attached.

**Only your words count as yours.** Text a harness puts into the conversation
(skill documents Claude Code loads, image notes, "continue" nudges, compaction
summaries, Codex's attached-file headers) and agent-to-agent sessions (Codex's
safety reviewer and spawned subagents) are never read.

**Whole conversations:** new turns are read in full, in windows of up to 16,000
characters (one model call plus one summary each). The bookmark advances after
every window, so a failure resumes at the window that failed.

**Secrets:** transcripts are scrubbed (AWS keys, GitHub/OpenAI-style tokens,
bearer tokens, private-key blocks, `password=`/`api_key=`-style assignments,
high-entropy strings) *before* the LLM ever sees the text.

### Background extraction (the watcher)

You don't have to wait for a session to end. Every 30 seconds the daemon
looks at the transcripts changed in the last 7 days (so nothing is lost while
the Mac sleeps) and reads one **once it has been quiet for 10 minutes**: a
whole exchange at a time, with its context, instead of a few lines as they
arrive. A session that never pauses is still read at least hourly. The check
compares each file's size and modified time with its last complete read, so
idle transcripts cost nothing; a failed read is retried after an hour, so a
stubborn failure can't burn the budget. The SessionEnd hook still gives the
immediate final pass at close.

Tuning (config.py / env): `YAADEIN_WATCH_INTERVAL` (0 disables),
`YAADEIN_WATCH_QUIET`, `YAADEIN_WATCH_MAX_WAIT`, `YAADEIN_WATCH_LOOKBACK`.

### Manual extraction

Mine any transcript on demand (useful for sessions that ended while the
daemon was down, or other harnesses without hooks):

```bash
curl -X POST http://127.0.0.1:8899/memory/extract \
  -H 'Content-Type: application/json' \
  -d '{"transcript_path": "~/.claude/projects/<project-dir>/<session-id>.jsonl",
       "project_path": "/path/to/the/repo",
       "session_id": "<session-id>"}'
```

Each transcript is processed once per content-hash — re-POSTing is a no-op
until the file changes. Failed extractions (model unavailable, monthly budget
reached, unparseable LLM output) are **not** marked processed and are retried
on the next pass.

**Goals from older conversations.** Conversations read before goals existed
can be searched again for goals only (no new episodes, bookmarks untouched;
each transcript once per content, so a re-run only costs what changed):

```bash
curl -X POST 'http://127.0.0.1:8899/memory/goals/backfill?days=365'
```

### Your rules

Yaadein is the one source of truth for everything about you, your own name
and rules included. They're kept in one row (schema v6), every change is
audited, and `memory_briefing` returns them first, so every harness that
reads your memory (J.ai, Claude Code, Codex) follows them word for word. J.ai's
Memory page edits them here.

```bash
curl http://127.0.0.1:8899/rules                                  # {name, rules, updated_at}
curl -X PUT http://127.0.0.1:8899/rules -H 'content-type: application/json' \
  -d '{"name": "Sam", "rules": "Ask before pushing."}'
```

### The profile page and tidying up

**Profile page.** Once a day (checked hourly; only if memories changed), the
daemon writes one short page about you from every active memory: who you
are, your goals, your projects and where each stands, decisions, likes and
dislikes, and open threads. One model call, about $0.003. Every bullet cites
the memories behind it as `[n]`, and the stored page maps each `n` to a
memory id, so any statement traces back to its memory, quote and
conversation. Versions are kept.

```bash
curl http://127.0.0.1:8899/memory/profile                    # latest page + sources
curl -X POST http://127.0.0.1:8899/memory/profile/rebuild    # build one now
```

**Tidy.** Reviews every active memory for duplicates and noise. Memories are
ordered by meaning within each project so duplicates sit side by side, and
the model reviews 60 at a time. A duplicate is marked superseded by the note
kept (which is reinforced and becomes yours if you said the duplicate); noise
(one-session details, things the code already says, one-off tasks labelled as
goals) is archived; a note filed under the wrong kind is relabelled. A merge
also needs the two notes to be close in meaning (cosine ≥ 0.80) and must not
hide a name or number, since the model calls related notes duplicates.
Applying a reviewed report applies exactly it, skipping any note that changed
since. Nothing is deleted, every change is audited with its
reason, and memories you confirmed are never touched. A dry run is the
default; its report lands in `memory_store/reports/`.

```bash
curl -X POST 'http://127.0.0.1:8899/memory/tidy'              # dry run: report only
curl -X POST 'http://127.0.0.1:8899/memory/tidy?report=tidy-<time>-dry-run.json'  # apply exactly that report
curl -X POST 'http://127.0.0.1:8899/memory/tidy?apply=true'   # review again and apply
# undo one change: clear superseded_by, or set status back to 'proposed'
sqlite3 memory_store/memories.db "SELECT ts, action, memory_id, detail FROM audit_log WHERE action IN ('supersede','status:archived') ORDER BY id DESC LIMIT 20;"
```

Goal search, tidy and profile builds share one lock: one runs at a time.

### Inspecting the brain

**CLI** (the database is a plain file — `memory_store/memories.db`):

```bash
# everything it remembers
sqlite3 memory_store/memories.db "SELECT content, category, status, confidence FROM memories;"

# with receipts: evidence quote + which session taught it
sqlite3 memory_store/memories.db "SELECT content, evidence, source_session FROM memories;"

# trace one memory: which app, chat or run, and the exact quote it came from
sqlite3 memory_store/memories.db "SELECT source_harness, source_session, evidence FROM memories WHERE id='<memory-id>';"

# ...and the extraction pass behind it: transcript, turns read, model that answered, cost
sqlite3 memory_store/memories.db "SELECT ts, detail FROM audit_log WHERE action='extract' AND detail LIKE '%<memory-id>%';"

# what the gates threw away in recent passes, and why
sqlite3 memory_store/memories.db "SELECT ts, json_extract(detail,'$.rejected') FROM audit_log WHERE action='extract' ORDER BY id DESC LIMIT 5;"

# what hosted extraction has cost, month by month
cat memory_store/.llm_spend.json

# what's still unconfirmed (auto-extracted, awaiting promotion)
sqlite3 memory_store/memories.db "SELECT content FROM memories WHERE status='proposed';"

# which memories actually get used
sqlite3 memory_store/memories.db "SELECT content, times_retrieved FROM memories ORDER BY times_retrieved DESC;"

# the full event history (add / retrieve / reinforce / forget)
sqlite3 memory_store/memories.db "SELECT ts, action, memory_id FROM audit_log ORDER BY id;"
```

**GUI:** `brew install --cask db-browser-for-sqlite`, then:

```bash
open -a "DB Browser for SQLite" ~/workplace/yaadein/memory_store/memories.db
```

Browse Data tab → `memories` table. Treat it as a **viewer**: pending edits
hold a write lock that can collide with the daemon ("database is locked").
Prefer `forget_memory` over hand-deleting rows so the audit log stays true.

### Wiping the memory

```bash
# stop the daemon first, then:
rm -rf ~/workplace/yaadein/memory_store
# restart the daemon — it starts with an empty brain
```

SQLite is the source of truth and Chroma is a derived index, so deleting
only `memory_store/chroma_db/` loses nothing but the search index.

---

## Configuration

Everything tunable lives in [config.py](config.py), and every knob can be
overridden per-run with a `YAADEIN_*` environment variable — no file edits:

| Env var | Default | What it controls |
|---|---|---|
| `YAADEIN_HOST` / `YAADEIN_PORT` | `127.0.0.1` / `8899` | where the daemon listens |
| `YAADEIN_OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint |
| `YAADEIN_EMBED_MODEL` | `nomic-embed-text` | embedding model (always local, via Ollama) |
| `YAADEIN_LLM_PROVIDER` | `openrouter` if a key is set, else `ollama` | where the extraction LLM runs |
| `OPENROUTER_API_KEY` (or `YAADEIN_OPENROUTER_API_KEY`) | none | OpenRouter key for hosted extraction |
| `YAADEIN_OPENROUTER_MODELS` | `qwen/qwen3.7-flash,google/gemma-4-26b-a4b-it` | hosted models, tried in order |
| `YAADEIN_LLM_MONTHLY_BUDGET_USD` | `2.0` | hard monthly cap on hosted spend; extraction pauses when reached |
| `YAADEIN_LLM_MODEL` | `gemma4` | local extraction model when the provider is `ollama` |
| `YAADEIN_LLM_TIMEOUT` | `180` | seconds before a model call is abandoned (and retried later) |
| `YAADEIN_DATA_DIR` | `./memory_store` | where the brain lives |
| `YAADEIN_WATCH_INTERVAL` | `30` | watcher sweep seconds (0 = off) |
| `YAADEIN_WATCH_QUIET`, `YAADEIN_WATCH_MAX_WAIT`, `YAADEIN_WATCH_LOOKBACK` | `600`, `3600`, 7 days | read after this long quiet; at most this long a wait; how far back to look |
| `YAADEIN_WATCH_SOURCES` | J.ai chats + J.ai runs + Claude Code + Codex + Kiro | JSON list of watch sources (below) |
| `YAADEIN_JAI_TRANSCRIPTS` | `../Assistant/data/yaadein-sync` | where J.ai writes its chat and run transcripts |
| `YAADEIN_TOP_K`, `YAADEIN_MAX_PER_SESSION`, `YAADEIN_CONFIDENCE_FLOOR`, `YAADEIN_REINFORCE_THRESHOLD`, `YAADEIN_TRANSCRIPT_MAX_CHARS` | see config.py | recall & gate tuning |
| `YAADEIN_EPISODE_EXCERPT_MAX_CHARS` | `6000` | verbatim excerpt cap per episode |
| `YAADEIN_EPISODE_RECENCY_WEIGHT` / `YAADEIN_EPISODE_RECENCY_HALFLIFE_DAYS` | `0.15` / `7.0` | recency bonus in conversation search |

**Watch sources** make harness support pluggable. Each source names a
transcript directory, a glob, a harness label, and a transcript `format`:

```json
[{"root": "~/.claude/projects", "glob": "*/*.jsonl",
  "harness": "claude-code", "format": "claude-jsonl"},
 {"root": "~/.codex/sessions", "glob": "*/*/*/*.jsonl",
  "harness": "codex", "format": "codex-jsonl"}]
```

Formats map to parsers in `yaadein/transcript.py` (`PARSERS`). A source
whose format has no parser yet is skipped with a warning at startup — the
Codex source reads Codex Desktop JSONL sessions, while the Kiro source ships
pre-configured and lights up automatically the day a `kiro-sessions` parser
is registered. **Adding a new harness = one parser function + one registry
line + one source entry.**

## Architecture in one paragraph

Each memory is a SQLite row (content, category, scope, `status`
proposed→confirmed→archived, confidence, evidence, source session,
retrieval counters, supersedence pointers) plus a Chroma entry under the
same id holding only the content's embedding. Reads that need *meaning*
("what's relevant to X?") ask Chroma for nearby ids, then SQLite for the
truth about each id (trust, scope, lifecycle) — Chroma nominates, SQLite
decides. Reads that need *reporting* (`memory_briefing`) never touch Chroma
at all. Writes hit SQLite first, then Chroma, and roll back the row if
indexing fails — a memory is never stored-but-unfindable. Every mutation is
audit-logged.

## Code map & how a memory flows

Every module now carries purpose docstrings — this table is the index:

| File | What it is | Depends on |
|---|---|---|
| `server.py` | Daemon entrypoint: FastAPI + MCP-over-SSE, `/memory/extract`, goal search, tidy and profile endpoints, watcher and profile schedule | everything below |
| `config.py` | All knobs, env-overridable (`YAADEIN_*`) | — |
| `yaadein/schema.py` | SQLite tables + versioned migrations | — |
| `yaadein/types.py` | `Memory`, `Episode` and `Candidate` dataclasses | — |
| `yaadein/store.py` | **Truth layer**: CRUD on memories, every mutation audit-logged | schema, types |
| `yaadein/vector_index.py` | **Meaning layer**: Chroma embeddings, `Embedder` protocol | utils/chroma_client |
| `yaadein/scopes.py` | Project identity: git remote → repo root → path | — |
| `yaadein/service.py` | The brain's API: remember/propose/recall/briefing/forget/find_similar/reinforce | store, vector_index, scopes |
| `yaadein/mcp_tools.py` | The six MCP tool definitions + dispatch (descriptions steer agent behavior) | service, scopes |
| `yaadein/transcript.py` | Claude Code + Codex parsers, `PARSERS` registry, reading windows | — |
| `yaadein/redact.py` | Secret scrubbing (secret env values + patterns + long hex + entropy) — runs before any LLM sees text | — |
| `yaadein/gates.py` | Hallucination defense: grounding, budget, confidence floor, batch dedupe | types, config |
| `yaadein/llm.py` | `TextGenerator` protocol, `OpenRouterGenerator` (fallback models, retries, spend cap), `OllamaGenerator`, `build_generator()` | config |
| `yaadein/extractor.py` | Pipeline orchestrator: hash idempotency + turn bookmark + reinforce-vs-propose; goals-only pass | all of the above |
| `yaadein/watcher.py` | Finds recent transcripts, decides when each is due (`ReadingSchedule`), sniffs their project cwd | — |
| `yaadein/tidy.py` | Duplicate/noise review: embedding-ordered batches, validated verdicts, reversible changes | service, llm |
| `yaadein/profile.py` | The profile page: note numbering, citations → memory ids, daily rebuild rule | service, llm |
| `utils/*` | Small helpers: chroma client, file hash, processed-log, ollama check | — |

**Flow 1 — explicit save** (agent calls `remember`):

```
MCP client ──SSE──► server.handle_call_tool
  └► mcp_tools.handle_memory_tool("remember")
       └► service.remember(content, ...)          status=confirmed
            ├► store.add(row)  ── SQLite INSERT + audit "add"
            └► vector_index.add(id, content)  ── embed via Ollama → Chroma
                 (on failure: store.forget(id) rolls the row back)
```

**Flow 2 — recall** (agent asks "what do we know about X?"):

```
service.recall(query, project_key)
  1. vector_index.query(query)      Chroma nominates ids by meaning
  2. store.get(id) per hit          SQLite decides: scope? archived? superseded?
  3. + keyword bonus, sort, top-5
  4. store.record_retrieval(ids)    counters tick → future promote/decay fuel
```

**Flow 3 — auto-extraction** (hook, watcher, or manual POST):

```
POST /memory/extract ──background──► extractor.extract(path)
  0. hash check: unchanged file? → skip.  bookmark: slice turns[seen:]
  1. transcript parser              jsonl → Turns; harness text marked injected
     transcript_windows             new turns → ≤16k-char windows; steps 2-8 per window
  2. redact.redact                  secrets never reach the LLM
  3. llm.generate(distill prompt)   the extraction LLM proposes candidate facts
  4. llm.generate(summary prompt)   summary (LLM call #2), skipped if no episode index
  5. gates.apply_gates              evidence not in the window → rejected; max 12;
                                    every rejection + reason goes to the audit
  6. per survivor: service.find_similar ≥ 0.85?
       yes → service.reinforce      (same fact re-learned = confidence +0.1)
       no  → service.propose        status=proposed, stamped with episode_id
  7. service.record_episode         redacted excerpt + transcript pointer,
                                    preset episode id, using the step-4 summary
  8. bookmark advanced past the window (hash saved after the last one)
     ordering is atomic-retryable (R9.1): any failure before step 8 leaves
     the window unprocessed — a retry re-runs that window; dedup bounds it
```

**Flow 4 — the watcher loop** (`server.start_transcript_watcher`):

```
every WATCH_INTERVAL seconds, per configured source (claude-code, codex, kiro…):
  format has a parser? ── no → skipped with a warning at startup
  watcher.find_recent_transcripts(root, glob)   modified in the lookback (7 days)
  watcher.ReadingSchedule.due(...)              changed since last read (size+mtime)
                                                and quiet 10 min, or waited 1 h
  watcher.sniff_project_path(transcript)        cwd from the file's own entries
  └► Flow 3 for each; a failure backs off for an hour
```

## Development

```bash
./venv/bin/pytest            # full suite (~220 tests), no Ollama, network or API key required; never touches memory_store/
./venv/bin/pytest -m eval    # extraction-quality evals (needs live Ollama)
```

The eval harness (`tests/test_extraction_eval.py`) is how the distill
prompt and quality gates get tuned: add fixture transcripts with expected
memories and measure.

## Troubleshooting

| Symptom | Cause → fix |
|---|---|
| `claude mcp list` shows ✗ for yaadein | Daemon not running → `./venv/bin/python server.py`; then `curl :8899/health` |
| Agent session has no memory tools | Session predates registration → open a new session |
| Memories only exist in one project | Server registered at local scope → re-add with `--scope user` |
| `Address already in use` on start | A stale daemon holds the port → `lsof -nP -iTCP:8899 -sTCP:LISTEN`, kill that PID (use `-sTCP:LISTEN` — plain `lsof -ti :8899` also lists *client* connections, e.g. your browser) |
| `database is locked` | DB Browser has unsaved edits → Write Changes or close it |
| `memory_store/` missing | Nothing remembered yet — created on first write |
| Extraction produced nothing | Check daemon log; likely gates rejected everything (working as designed) or the model was unavailable (retried automatically on the next pass) |
| Log says `monthly LLM budget ... reached` | This month's cap is spent; extraction resumes next month, or raise `YAADEIN_LLM_MONTHLY_BUDGET_USD`. Spend is in `memory_store/.llm_spend.json` |
| Log says `no OpenRouter API key` | Set `OPENROUTER_API_KEY`, or `YAADEIN_LLM_PROVIDER=ollama` to run locally |
| Recall feels slow | The time is Ollama's embedding call, not the databases |

## Roadmap (Plan 3)

- **Lifecycle engine:** contradiction chains (new facts supersede old, with
  human-in-the-loop for confirmed conflicts), promote/decay from usage.
- **Inspector CLI:** `yaad list | show | confirm | conflicts`.
- **Full BM25 in recall** — deliberately deferred (YAGNI): today's recall is
  semantic search + a keyword bonus, which is plenty at one-sentence-fact
  scale. Upgrade trigger: exact-keyword memories ranking below fuzzy
  matches, or the store passing ~1,000 memories. One-function change
  (`recall` in `yaadein/service.py`).

Design history lives in [docs/specs](docs/specs) and [docs/plans](docs/plans).
Yaadein began life inside [Recall](https://github.com/j-ai-01/rag-pipeline),
a local RAG engine, and was extracted once it grew its own identity.

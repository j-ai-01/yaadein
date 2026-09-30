import json
import math
import threading
import pytest
from yaadein.extractor import Extractor, _parse_candidates
from yaadein.service import MemoryService
from yaadein.store import MemoryStore
from yaadein.vector_index import MemoryVectorIndex


class FakeEmbedder:
    _axes = ["pytest", "deploy", "auth", "coffee"]

    def embed(self, text):
        words = text.lower()
        vec = [1.0 if axis in words else 0.01 for axis in self._axes]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


class CannedGenerator:
    def __init__(self, response):
        self._response = response
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self._response


def write_transcript(tmp_path, user_text):
    p = tmp_path / "session.jsonl"
    p.write_text(json.dumps(
        {"type": "user", "message": {"role": "user", "content": user_text}}
    ))
    return p


def canned_json(evidence):
    return json.dumps([{
        "content": "User prefers pytest over unittest",
        "category": "preference", "scope": "user",
        "confidence": 0.9, "evidence_quote": evidence,
    }])


def canned_json_multi():
    return json.dumps([
        {
            "content": "User prefers pytest over unittest",
            "category": "preference", "scope": "user",
            "confidence": 0.9, "evidence_quote": "pytest over unittest",
        },
        {
            "content": "Deploys go through the blue pipeline",
            "category": "fact", "scope": "user",
            "confidence": 0.8, "evidence_quote": "through the blue pipeline",
        },
    ])


def make_extractor(tmp_path, generator):
    store = MemoryStore(tmp_path / "memories.db")
    index = MemoryVectorIndex(
        chroma_dir=tmp_path / "chroma", embedder=FakeEmbedder(),
        collection_name="test_memories",
    )
    service = MemoryService(store=store, vector_index=index)
    extractor = Extractor(
        service=service, generator=generator,
        extract_log=tmp_path / ".extracted.json",
    )
    return extractor, store, service


def test_end_to_end_writes_proposed_memory_with_provenance(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, _ = make_extractor(tmp_path, gen)
    result = extractor.extract(transcript, session_id="sess-9")
    assert len(result.written) == 1
    row = store.get(result.written[0])
    assert row.status == "proposed"
    assert row.source_session == "sess-9"
    assert row.source_harness == "claude-code"


def test_codex_jsonl_extraction_writes_proposed_memory(tmp_path):
    transcript = tmp_path / "codex.jsonl"
    transcript.write_text("\n".join([
        json.dumps({
            "type": "session_meta",
            "payload": {"cwd": "/Users/me/workplace/yaadein"},
        }),
        json.dumps({
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "internal instructions"}],
            },
        }),
        json.dumps({
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "I prefer pytest over unittest, always."}],
            },
        }),
        json.dumps({
            "type": "event_msg",
            "payload": {
                "type": "user_message",
                "message": "I prefer pytest over unittest, always.",
            },
        }),
        json.dumps({
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Noted."}],
            },
        }),
        json.dumps({
            "type": "response_item",
            "payload": {
                "type": "function_call",
                "name": "exec_command",
                "arguments": "{}",
            },
        }),
    ]))
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, _ = make_extractor(tmp_path, gen)

    result = extractor.extract(
        transcript,
        source_harness="codex",
        session_id="codex-session-1",
        transcript_format="codex-jsonl",
    )

    assert result.error is None
    assert len(result.written) == 1
    row = store.get(result.written[0])
    assert row.status == "proposed"
    assert row.source_harness == "codex"
    assert row.source_session == "codex-session-1"
    assert "internal instructions" not in gen.prompts[0]
    assert "function_call" not in gen.prompts[0]


def test_redaction_happens_before_llm_sees_transcript(tmp_path):
    transcript = write_transcript(tmp_path, "my key is AKIAIOSFODNN7EXAMPLE ok")
    gen = CannedGenerator("[]")
    extractor, _, _ = make_extractor(tmp_path, gen)
    extractor.extract(transcript)
    assert "AKIAIOSFODNN7EXAMPLE" not in gen.prompts[0]


def test_second_run_is_idempotent(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, _ = make_extractor(tmp_path, gen)
    extractor.extract(transcript)
    second = extractor.extract(transcript)
    assert second.already_processed is True
    assert len(store.list()) == 1


def test_near_duplicate_reinforces_instead_of_writing(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, service = make_extractor(tmp_path, gen)
    existing = service.propose(
        content="User prefers pytest over unittest",
        category="preference", scope_type="user", scope_key="*", confidence=0.7,
    )
    result = extractor.extract(transcript)
    assert result.reinforced == [existing.id]
    assert result.written == []
    assert len(store.list()) == 1
    assert store.get(existing.id).confidence == pytest.approx(0.8)


def test_generator_failure_is_returned_and_retryable(tmp_path):
    class ExplodingGenerator:
        def generate(self, prompt):
            raise RuntimeError("model gone")

    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    extractor, store, _ = make_extractor(tmp_path, ExplodingGenerator())
    result = extractor.extract(transcript)
    assert result.error is not None
    assert store.list() == []
    retry = extractor.extract(transcript)  # not marked processed
    assert retry.already_processed is False


def test_parse_candidates_tolerates_prose_around_json():
    raw = 'Sure! Here you go:\n[{"content": "User prefers pytest over unittest", "category": "preference", "scope": "user", "confidence": 0.9, "evidence_quote": "pytest"}]\nHope that helps.'
    assert len(_parse_candidates(raw)) == 1


def test_parse_candidates_returns_empty_on_garbage():
    assert _parse_candidates("no json here") is None
    assert _parse_candidates('[{"content": 42}]') == []


def test_unparseable_llm_output_is_returned_and_retryable(tmp_path):
    gen = CannedGenerator("Sorry, I can't help with that right now.")
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    extractor, store, _ = make_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    assert result.error is not None
    assert store.list() == []
    retry = extractor.extract(transcript)  # not marked processed
    assert retry.already_processed is False


def test_embedder_failure_mid_batch_is_returned_and_retryable(tmp_path):
    class CountingEmbedder:
        def __init__(self):
            self.calls = 0

        def embed(self, text):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("embedding backend unavailable")
            return FakeEmbedder().embed(text)

    transcript = write_transcript(
        tmp_path,
        "I prefer pytest over unittest, always. Deploys go through the blue pipeline.",
    )
    gen = CannedGenerator(canned_json_multi())
    store = MemoryStore(tmp_path / "memories.db")
    index = MemoryVectorIndex(
        chroma_dir=tmp_path / "chroma", embedder=CountingEmbedder(),
        collection_name="test_memories",
    )
    service = MemoryService(store=store, vector_index=index)
    extractor = Extractor(
        service=service, generator=gen, extract_log=tmp_path / ".extracted.json",
    )

    result = extractor.extract(transcript)

    assert result.error is not None
    # whatever was already written before the failure stays recorded in the result
    assert len(result.written) == 1
    retry = extractor.extract(transcript)  # not marked processed
    assert retry.already_processed is False


def test_extract_survives_cross_thread_service_use(tmp_path):
    """The service's singleton SQLite connection is created on the main thread but
    extraction runs on a background threadpool thread (see mcp_server._run_extraction).
    Without check_same_thread=False this raises sqlite3.ProgrammingError."""
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, service = make_extractor(tmp_path, gen)

    # Touch the service on the main thread first, mirroring get_memory_service()'s
    # singleton being constructed on the main thread before background use.
    service.propose(
        content="warm up the connection", category="fact",
        scope_type="user", scope_key="*", confidence=0.5,
    )

    results = []

    def run():
        results.append(extractor.extract(transcript))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()

    assert len(results) == 1
    result = results[0]
    assert result.error is None
    assert result.written or result.reinforced


def test_bookmark_second_pass_mines_only_new_turns(tmp_path):
    """The bookmark: a grown transcript re-mines ONLY the added turns."""
    transcript = tmp_path / "session.jsonl"
    turn_a = json.dumps({"type": "user", "message": {"role": "user", "content": "I prefer pytest over unittest, always."}})
    turn_b = json.dumps({"type": "user", "message": {"role": "user", "content": "Also we deploy with the blue pipeline."}})
    transcript.write_text(turn_a)

    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, _ = make_extractor(tmp_path, gen)
    extractor.extract(transcript)
    assert "pytest over unittest" in gen.prompts[0]

    transcript.write_text(turn_a + "\n" + turn_b)  # transcript grows

    class AssertingGenerator:
        def __init__(self):
            self.prompts = []

        def generate(self, prompt):
            self.prompts.append(prompt)
            assert "blue pipeline" in prompt, "new turn must be visible"
            assert "pytest over unittest" not in prompt, "old turn must NOT be re-read"
            return "[]"

    extractor._generator = AssertingGenerator()
    result = extractor.extract(transcript)
    assert result.error is None
    assert len(store.list()) == 1  # nothing duplicated


def test_bookmark_unchanged_transcript_still_skips(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, _, _ = make_extractor(tmp_path, gen)
    extractor.extract(transcript)
    assert extractor.extract(transcript).already_processed is True


def test_bookmark_tolerates_legacy_bare_hash_log(tmp_path):
    from utils.file_hash import file_hash
    from utils.ingest_tracker import save_ingested

    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    log = tmp_path / ".extracted.json"
    save_ingested({str(transcript): file_hash(transcript)}, log)  # legacy format
    gen = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor, _, _ = make_extractor(tmp_path, gen)
    assert extractor.extract(transcript).already_processed is True


class SequencedGenerator:
    """Returns queued responses in order; raises when exhausted."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if not self._responses:
            raise RuntimeError("no more canned responses")
        return self._responses.pop(0)


def make_episodic_extractor(tmp_path, generator):
    store = MemoryStore(tmp_path / "memories.db")
    service = MemoryService(
        store=store,
        vector_index=MemoryVectorIndex(tmp_path / "cf", FakeEmbedder(), "t_facts"),
        episode_index=MemoryVectorIndex(tmp_path / "ce", FakeEmbedder(), "t_eps"),
    )
    extractor = Extractor(service=service, generator=generator,
                          extract_log=tmp_path / ".extracted.json")
    return extractor, store, service


def test_pass_creates_episode_with_stamped_facts(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = SequencedGenerator([
        canned_json("I prefer pytest over unittest"),
        "We discussed testing preferences. Sam prefers pytest.",
    ])
    extractor, store, _ = make_episodic_extractor(tmp_path, gen)
    result = extractor.extract(transcript, session_id="sess-9")
    assert result.episode_id and result.episode_id.startswith("ep_")
    episode = store.get_episode(result.episode_id)
    assert episode.summary.startswith("We discussed testing")
    assert "pytest over unittest" in episode.excerpt  # redacted excerpt of window
    assert store.get(result.written[0]).episode_id == result.episode_id
    assert store.fact_ids_for_episode(result.episode_id) == result.written


def test_zero_fact_pass_still_creates_episode(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = SequencedGenerator(["[]", "Small talk about testing tools."])
    extractor, store, _ = make_episodic_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    assert result.written == []
    assert result.episode_id is not None
    assert store.get_episode(result.episode_id) is not None


def test_summary_failure_aborts_pass_before_any_writes(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = SequencedGenerator([canned_json("I prefer pytest over unittest")])  # no 2nd response
    extractor, store, _ = make_episodic_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    assert result.error is not None
    assert store.list() == [] and store.list_episodes() == []  # R9.1: nothing written
    # the transcript was never marked processed:
    gen2 = SequencedGenerator([canned_json("I prefer pytest over unittest"), "Summary."])
    extractor._generator = gen2
    assert extractor.extract(transcript).already_processed is False


def test_episode_excerpt_is_redacted_and_capped(tmp_path):
    from config import MEMORY_EPISODE_EXCERPT_MAX_CHARS

    transcript = write_transcript(
        tmp_path, "my key is AKIAIOSFODNN7EXAMPLE, please don't leak it"
    )
    gen = SequencedGenerator(["[]", "Talked about credentials handling."])
    extractor, store, _ = make_episodic_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    episode = store.get_episode(result.episode_id)
    assert "AKIAIOSFODNN7EXAMPLE" not in episode.excerpt
    assert len(episode.excerpt) <= MEMORY_EPISODE_EXCERPT_MAX_CHARS


def test_no_episode_index_skips_summary_call_entirely(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = SequencedGenerator([canned_json("I prefer pytest over unittest")])  # ONE response only
    extractor, store, _ = make_extractor(tmp_path, gen)  # existing helper: no episode index
    result = extractor.extract(transcript)
    assert result.error is None and result.episode_id is None
    assert len(gen.prompts) == 1  # summary LLM call never happened
    assert store.get(result.written[0]).episode_id is None


def test_parse_candidates_returns_none_on_invalid_json_array():
    """A JSON-array-looking string that fails to decode returns None (retryable), not []."""
    from yaadein.extractor import _parse_candidates
    assert _parse_candidates("[not valid json,,,]") is None


def test_parse_candidates_skips_items_with_bad_field_types():
    """An item with the right keys but a non-numeric confidence is dropped, not raised."""
    from yaadein.extractor import _parse_candidates
    raw = json.dumps([{
        "content": "User prefers pytest", "category": "preference",
        "scope": "user", "confidence": "not-a-number", "evidence_quote": "pytest",
    }])
    assert _parse_candidates(raw) == []


def test_bookmark_reset_when_transcript_shrinks(tmp_path):
    """If the log's bookmark exceeds the current turn count (rewritten/truncated
    transcript), extraction resets to mining from the start instead of slicing negatively."""
    transcript = tmp_path / "session.jsonl"
    transcript.write_text("\n".join([
        json.dumps({"type": "user", "message": {"role": "user", "content": "one"}}),
        json.dumps({"type": "user", "message": {"role": "user", "content": "two"}}),
        json.dumps({"type": "user", "message": {"role": "user", "content": "three"}}),
    ]))
    gen = CannedGenerator("[]")
    extractor, store, _ = make_extractor(tmp_path, gen)
    extractor.extract(transcript)  # bookmark becomes 3

    # transcript rewritten/truncated to a single turn
    transcript.write_text(json.dumps(
        {"type": "user", "message": {"role": "user", "content": "I prefer pytest over unittest, always."}}
    ))
    gen2 = CannedGenerator(canned_json("I prefer pytest over unittest"))
    extractor._generator = gen2
    result = extractor.extract(transcript)
    assert result.error is None
    assert "pytest over unittest" in gen2.prompts[0]  # re-mined from the start


def test_empty_episode_summary_is_returned_as_error(tmp_path):
    """An episode summary that is blank/whitespace-only aborts the pass with an error."""
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = SequencedGenerator([canned_json("I prefer pytest over unittest"), "   "])
    extractor, store, _ = make_episodic_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    assert result.error == "empty episode summary"
    assert store.list() == [] and store.list_episodes() == []


def test_project_scope_candidate_uses_resolved_project_key(tmp_path):
    """A candidate scoped 'project' is proposed under the resolved project_key,
    not the user scope, when project_path is supplied."""
    transcript = write_transcript(tmp_path, "We always deploy through the blue pipeline.")
    candidate_json = json.dumps([{
        "content": "Deploys go through the blue pipeline",
        "category": "fact", "scope": "project",
        "confidence": 0.9, "evidence_quote": "deploy through the blue pipeline",
    }])
    gen = CannedGenerator(candidate_json)
    extractor, store, _ = make_extractor(tmp_path, gen)
    result = extractor.extract(transcript, project_path=str(tmp_path))
    assert len(result.written) == 1
    saved = store.get(result.written[0])
    assert saved.scope_type == "project"
    assert saved.scope_key != "*"


def test_episode_write_failure_is_returned_and_retryable(tmp_path):
    """If record_episode raises (e.g. index failure), the error is surfaced and
    the transcript is NOT marked processed so a retry can succeed later."""
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = SequencedGenerator([
        canned_json("I prefer pytest over unittest"),
        "We discussed testing preferences.",
    ])
    extractor, store, service = make_episodic_extractor(tmp_path, gen)

    def exploding_record_episode(**kwargs):
        raise RuntimeError("index write failed")

    service.record_episode = exploding_record_episode
    result = extractor.extract(transcript)
    assert result.error is not None
    assert "episode write failed" in result.error

    gen2 = SequencedGenerator([
        canned_json("I prefer pytest over unittest"),
        "We discussed testing preferences.",
    ])
    extractor2, _, _ = make_episodic_extractor(tmp_path, gen2)
    # reuse same extract_log path to check retryability
    extractor2._extract_log = extractor._extract_log
    retry = extractor2.extract(transcript)
    assert retry.already_processed is False


def test_build_extractor_wires_singleton_service_and_configured_generator(monkeypatch):
    """build_extractor() wires the process-wide MemoryService singleton and the
    generator build_generator() selects, without any real model connection."""
    import yaadein.extractor as extractor_module
    import yaadein.service as service_module
    import yaadein.llm as llm_module

    fake_service = object()
    monkeypatch.setattr(service_module, "get_memory_service", lambda: fake_service)
    monkeypatch.setattr(llm_module, "build_generator", lambda: "fake-generator-instance")

    built = extractor_module.build_extractor()
    assert built._service is fake_service
    assert built._generator == "fake-generator-instance"


class LoggingGenerator(CannedGenerator):
    """A canned generator that, like the real ones, logs which model answered and the cost."""

    def __init__(self, response, model="qwen/qwen3.7-flash", cost=0.0004):
        from yaadein.llm import CallLog
        super().__init__(response)
        self.calls = CallLog()
        self._model, self._cost = model, cost

    def generate(self, prompt):
        text = super().generate(prompt)
        self.calls.add(self._model, self._cost)
        return text


def audit_rows(store, action):
    return [json.loads(detail) for (detail,) in store._conn.execute(
        "SELECT detail FROM audit_log WHERE action = ? ORDER BY id", (action,))]


def test_each_pass_is_audited_with_source_model_cost_and_memories(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    gen = LoggingGenerator(canned_json("I prefer pytest over unittest"))
    extractor, store, _ = make_extractor(tmp_path, gen)
    result = extractor.extract(transcript, source_harness="jai-run", session_id="run-42")

    [entry] = audit_rows(store, "extract")
    assert entry["harness"] == "jai-run" and entry["session"] == "run-42"
    assert entry["transcript"] == str(transcript)
    assert entry["models"] == ["qwen/qwen3.7-flash"]
    assert entry["cost_usd"] == pytest.approx(0.0004)
    assert entry["written"] == result.written and entry["error"] is None
    assert entry["turns"] == [0, 1]


def test_unusable_model_output_is_still_audited_because_it_cost_money(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    extractor, store, _ = make_extractor(tmp_path, LoggingGenerator("not json at all"))
    result = extractor.extract(transcript, session_id="s1")
    assert result.error == "unparseable LLM output"
    [entry] = audit_rows(store, "extract")
    assert entry["error"] == "unparseable LLM output" and entry["cost_usd"] == pytest.approx(0.0004)


def test_call_logs_do_not_mix_across_threads():
    from yaadein.llm import CallLog
    log, seen = CallLog(), {}

    def worker(name):
        log.add(name)
        seen[name] = log.take()

    threads = [threading.Thread(target=worker, args=(f"model-{i}",)) for i in range(5)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert all(seen[name] == [{"model": name, "cost_usd": 0.0}] for name in seen)


def write_turns(tmp_path, texts):
    p = tmp_path / "long.jsonl"
    p.write_text("\n".join(
        json.dumps({"type": "user", "message": {"role": "user", "content": t}}) for t in texts
    ))
    return p


def test_long_transcript_is_read_in_full_one_window_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr("yaadein.extractor.MEMORY_TRANSCRIPT_MAX_CHARS", 120)
    texts = [f"Turn {i}: we deploy through the blue pipeline, step {i}." for i in range(8)]
    transcript = write_turns(tmp_path, texts)
    gen = LoggingGenerator("[]")
    extractor, store, _ = make_extractor(tmp_path, gen)

    result = extractor.extract(transcript, session_id="long")
    assert result.error is None
    assert len(gen.prompts) > 1
    read = "".join(gen.prompts)
    assert all(f"Turn {i}:" in read for i in range(8)), "no turn may be skipped"
    passes = audit_rows(store, "extract")
    assert [p["turns"] for p in passes] == sorted(p["turns"] for p in passes)
    assert passes[0]["turns"][0] == 0 and passes[-1]["turns"][1] == 8
    assert all(a["turns"][1] == b["turns"][0] for a, b in zip(passes, passes[1:]))
    assert extractor.extract(transcript).already_processed is True


def test_failure_mid_transcript_resumes_at_the_failed_window(tmp_path, monkeypatch):
    monkeypatch.setattr("yaadein.extractor.MEMORY_TRANSCRIPT_MAX_CHARS", 120)
    texts = [f"Turn {i}: we deploy through the blue pipeline, step {i}." for i in range(8)]
    transcript = write_turns(tmp_path, texts)
    gen = SequencedGenerator(["[]"])  # first window succeeds, second raises
    extractor, _, _ = make_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    assert result.error is not None
    first_window = gen.prompts[0]

    retry = CannedGenerator("[]")
    extractor._generator = retry
    assert extractor.extract(transcript).error is None
    assert retry.prompts[0] == gen.prompts[1], "resumes with the window that failed"
    assert all(prompt != first_window for prompt in retry.prompts), "finished window not re-read"


def test_rejected_candidates_are_audited_with_their_reason(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    response = json.dumps([
        {"content": "User prefers pytest over unittest", "category": "preference",
         "scope": "user", "confidence": 0.9, "evidence_quote": "I prefer pytest over unittest"},
        {"content": "User loves tabs over spaces", "category": "preference",
         "scope": "user", "confidence": 0.9, "evidence_quote": "tabs forever"},
    ])
    extractor, store, _ = make_extractor(tmp_path, LoggingGenerator(response))
    extractor.extract(transcript)
    [entry] = audit_rows(store, "extract")
    assert entry["gated_out"] == 1
    assert entry["rejected"] == [
        {"content": "User loves tabs over spaces", "category": "preference", "reason": "grounding"}
    ]


def test_transcript_of_only_injected_text_costs_no_model_call(tmp_path):
    transcript = tmp_path / "skill.jsonl"
    transcript.write_text(json.dumps({"type": "user", "isMeta": True, "message": {
        "role": "user", "content": [{"type": "text", "text": "Base directory for this skill: /x"}]}}))
    gen = CannedGenerator("[]")
    extractor, store, _ = make_extractor(tmp_path, gen)
    result = extractor.extract(transcript)
    assert result.error is None and gen.prompts == []
    assert audit_rows(store, "extract") == []
    assert extractor.extract(transcript).already_processed is True


def test_goals_are_extracted_as_their_own_category(tmp_path):
    transcript = write_transcript(tmp_path, "I want to buy a flat in Example Towers by June.")
    response = json.dumps([{
        "content": "User is buying a lakeside apartment in Example Towers, targeting June",
        "category": "goal", "scope": "user", "confidence": 0.9,
        "evidence_quote": "I want to buy a flat in Example Towers by June",
    }])
    extractor, store, _ = make_extractor(tmp_path, CannedGenerator(response))
    [memory_id] = extractor.extract(transcript).written
    assert store.get(memory_id).category == "goal"


def test_complete_read_records_size_and_mtime_for_the_watcher(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    extractor, _, _ = make_extractor(tmp_path, CannedGenerator("[]"))
    extractor.extract(transcript)
    record = json.loads((tmp_path / ".extracted.json").read_text())[str(transcript)]
    stat = transcript.stat()
    assert (record["size"], record["mtime"]) == (stat.st_size, stat.st_mtime)


def test_hash_match_backfills_size_and_mtime_on_old_records(tmp_path):
    from utils.file_hash import file_hash
    from utils.ingest_tracker import save_ingested

    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    log = tmp_path / ".extracted.json"
    save_ingested({str(transcript): {"hash": file_hash(transcript), "turns": 1}}, log)
    extractor, _, _ = make_extractor(tmp_path, CannedGenerator("[]"))
    assert extractor.extract(transcript).already_processed is True
    record = json.loads(log.read_text())[str(transcript)]
    assert record["size"] == transcript.stat().st_size and record["turns"] == 1


def said_by_response(said_by):
    return json.dumps([{
        "content": "User prefers pytest over unittest", "category": "preference",
        "scope": "user", "said_by": said_by, "confidence": 0.9,
        "evidence_quote": "I prefer pytest over unittest",
    }])


def test_who_said_it_is_stored_and_unknown_values_are_dropped():
    [assistant] = _parse_candidates(said_by_response("assistant"))
    [unknown] = _parse_candidates(said_by_response("the room"))
    assert assistant.said_by == "assistant" and unknown.said_by is None


def test_ai_suggestion_becomes_the_users_once_they_say_it(tmp_path):
    transcript = write_transcript(tmp_path, "I prefer pytest over unittest, always.")
    extractor, store, _ = make_extractor(tmp_path, CannedGenerator(said_by_response("assistant")))
    [memory_id] = extractor.extract(transcript).written
    assert store.get(memory_id).said_by == "assistant"

    store.reinforce(memory_id, "s2", said_by="assistant")
    assert store.get(memory_id).said_by == "assistant"
    store.reinforce(memory_id, "s3", said_by="user")
    assert store.get(memory_id).said_by == "user"
    store.reinforce(memory_id, "s4", said_by="assistant")
    assert store.get(memory_id).said_by == "user", "never downgraded"


def test_goal_pass_saves_only_goals_and_leaves_reading_state_alone(tmp_path):
    transcript = write_transcript(tmp_path, "I want to land an Acme SWE III role. I prefer pytest over unittest.")
    response = json.dumps([
        {"content": "User wants to land an Acme SWE III role", "category": "goal", "scope": "user",
         "said_by": "user", "confidence": 0.9, "evidence_quote": "I want to land an Acme SWE III role"},
        {"content": "User prefers pytest over unittest", "category": "preference", "scope": "user",
         "said_by": "user", "confidence": 0.9, "evidence_quote": "I prefer pytest over unittest"},
    ])
    gen = SequencedGenerator([response])  # one call: no summary, no episode
    extractor, store, _ = make_episodic_extractor(tmp_path, gen)

    result = extractor.find_goals(transcript, "claude-code", session_id="s1")

    assert result.error is None
    [goal] = [store.get(i) for i in result.written]
    assert (goal.category, goal.said_by, goal.source_session) == ("goal", "user", "s1")
    assert store.list_episodes() == []
    assert not (tmp_path / ".extracted.json").exists(), "bookmark untouched"
    [entry] = audit_rows(store, "extract")
    assert entry["pass"] == "goals"
    assert entry["rejected"] == [
        {"content": "User prefers pytest over unittest", "category": "preference", "reason": "not a goal"}
    ]


def test_goal_pass_failure_is_returned(tmp_path):
    transcript = write_transcript(tmp_path, "I want to land an Acme SWE III role.")
    extractor, store, _ = make_extractor(tmp_path, SequencedGenerator([]))
    assert extractor.find_goals(transcript, "claude-code").error is not None
    assert store.list() == []


def test_a_pass_stops_between_windows_at_its_deadline_and_the_next_continues(tmp_path, monkeypatch):
    monkeypatch.setattr("yaadein.extractor.MEMORY_TRANSCRIPT_MAX_CHARS", 120)
    texts = [f"Turn {i}: we deploy through the blue pipeline, step {i}." for i in range(8)]
    transcript = write_turns(tmp_path, texts)
    gen = LoggingGenerator("[]")
    extractor, _, _ = make_extractor(tmp_path, gen)

    # Already past the deadline: one window still gets read, then it stops.
    first = extractor.extract(transcript, stop_at=0)
    assert first.partial is True and first.error is None
    assert len(gen.prompts) == 1

    rest = extractor.extract(transcript)
    assert rest.partial is False and rest.error is None
    read = "".join(gen.prompts)
    assert all(f"Turn {i}:" in read for i in range(8)), "no turn skipped"
    assert gen.prompts.count(gen.prompts[0]) == 1, "the finished window isn't read again"
    assert extractor.extract(transcript).already_processed is True

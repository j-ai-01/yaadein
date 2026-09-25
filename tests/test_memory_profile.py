import json
import math
from datetime import datetime, timedelta, timezone

from yaadein import profile
from yaadein.schema import MIGRATIONS, connect, migrate, schema_version
from yaadein.service import MemoryService
from yaadein.store import MemoryStore
from yaadein.types import Memory
from yaadein.vector_index import MemoryVectorIndex


class FakeEmbedder:
    def embed(self, text):
        return [1 / math.sqrt(2), 1 / math.sqrt(2)]


def make_service(tmp_path):
    store = MemoryStore(tmp_path / "memories.db")
    index = MemoryVectorIndex(tmp_path / "chroma", FakeEmbedder(), "t_profile")
    return MemoryService(store=store, vector_index=index), store


class CannedGenerator:
    def __init__(self, response):
        self._response = response
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self._response


def mem(id, scope, created, category="fact"):
    return Memory(id=id, content=id, category=category, scope_type=scope[0],
                  scope_key=scope[1], created_at=created)


def test_notes_are_numbered_user_first_then_largest_project_oldest_first():
    ordered = profile.note_order([
        mem("small-1", ("project", "b"), "2026-09-02"),
        mem("big-2", ("project", "a"), "2026-09-05"),
        mem("big-1", ("project", "a"), "2026-09-01"),
        mem("me", ("user", "*"), "2026-09-09"),
    ])
    assert [m.id for m in ordered] == ["me", "big-1", "big-2", "small-1"]


def test_citations_map_numbers_to_memory_ids_and_count_unknown_ones():
    ordered = [mem("m1", ("user", "*"), "x"), mem("m2", ("user", "*"), "x")]
    sources, unknown = profile.citations("- Sam [1, 2]\n- Builds things [2] [7]", ordered)
    assert sources == {"1": "m1", "2": "m2"} and unknown == 1


def test_rebuild_is_due_daily_and_only_after_changes():
    now = datetime(2026, 9, 26, tzinfo=timezone.utc)
    fresh = {"created_at": (now - timedelta(hours=2)).isoformat(), "audit_mark": 10}
    stale = {"created_at": (now - timedelta(hours=25)).isoformat(), "audit_mark": 10}
    assert profile.is_due(None, 0, now)
    assert not profile.is_due(fresh, 99, now), "at most daily"
    assert not profile.is_due(stale, 10, now), "nothing changed"
    assert profile.is_due(stale, 11, now)


def test_build_stores_the_page_with_its_sources_and_audits_it(tmp_path):
    service, store = make_service(tmp_path)
    goal = service.propose(content="Land an Acme SWE III role", category="goal",
                           scope_type="user", scope_key="*", confidence=0.9, said_by="user")
    service.propose(content="Yaadein reads transcripts once quiet", category="fact",
                    scope_type="project", scope_key="yaadein", confidence=0.8, said_by="assistant")
    gen = CannedGenerator("## Goals\n- Land an Acme SWE III role [1]\n")

    page = profile.build(service, gen)

    assert "[1] (goal; said by the person;" in gen.prompts[0]
    assert "Project yaadein:" in gen.prompts[0] and "suggested by the AI" in gen.prompts[0]
    assert page["sources"] == {"1": goal.id} and page["memory_count"] == 2
    latest = service.latest_profile()
    assert latest["content"] == page["content"] and latest["sources"] == {"1": goal.id}
    assert not profile.is_due(latest, service.last_change(), datetime.now(timezone.utc))
    [entry] = [json.loads(r["detail"]) for r in store.audit_entries() if r["action"] == "profile"]
    assert entry["profile"] == page["id"] and entry["cited"] == 1


def test_retrieval_does_not_count_as_a_change_but_new_memories_do(tmp_path):
    service, _ = make_service(tmp_path)
    service.propose(content="first", category="fact", scope_type="user", scope_key="*", confidence=0.9)
    mark = service.last_change()
    service.recall("first")
    assert service.last_change() == mark
    service.propose(content="second", category="fact", scope_type="user", scope_key="*", confidence=0.9)
    assert service.last_change() > mark


def test_profiles_table_exists_after_migration(tmp_path):
    conn = connect(tmp_path / "m.db")
    migrate(conn)
    assert schema_version(conn) == len(MIGRATIONS)
    assert conn.execute("SELECT count(*) FROM profiles").fetchone()[0] == 0


def test_notes_the_person_confirmed_are_marked_as_theirs(tmp_path):
    service, _ = make_service(tmp_path)
    service.remember("Yaadein keeps search on Ollama", category="decision")
    service.propose(content="Yaadein moves search to ONNX", category="decision", scope_type="user",
                    scope_key="*", confidence=0.9, said_by="assistant")
    gen = CannedGenerator("## Decisions\n- Search stays on Ollama [1]")
    profile.build(service, gen)
    assert "(decision; confirmed by the person;" in gen.prompts[0]
    assert "(decision; suggested by the AI;" in gen.prompts[0]
    assert "overrides any note that disagrees" in gen.prompts[0]

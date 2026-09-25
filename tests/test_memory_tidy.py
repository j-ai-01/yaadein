import json
import math

import numpy as np

from yaadein.service import MemoryService
from yaadein.store import MemoryStore
from yaadein.tidy import BATCH_SIZE, _chain, batches, tidy, verdict
from yaadein.types import Memory
from yaadein.vector_index import MemoryVectorIndex


class FakeEmbedder:
    _axes = ["pytest", "deploy", "auth", "coffee"]

    def embed(self, text):
        vec = [1.0 if axis in text.lower() else 0.01 for axis in self._axes]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]


class CannedGenerator:
    def __init__(self, response):
        self._response = response
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self._response


def make_service(tmp_path):
    store = MemoryStore(tmp_path / "memories.db")
    index = MemoryVectorIndex(tmp_path / "chroma", FakeEmbedder(), "t_tidy")
    return MemoryService(store=store, vector_index=index), store


def memory(i, category="fact", status="proposed", scope=("user", "*")):
    return Memory(id=f"m{i}", content=f"note {i}", category=category,
                  scope_type=scope[0], scope_key=scope[1], status=status)


def test_chain_puts_similar_vectors_next_to_each_other():
    vectors = np.array([[1, 0], [0, 1], [0.99, 0.1], [0.1, 0.99]], dtype=float)
    order = _chain(vectors)
    assert sorted(order) == [0, 1, 2, 3]
    assert order[:2] == [0, 2] and set(order[2:]) == {1, 3}


def test_batches_stay_within_one_scope_and_the_batch_size():
    mems = [memory(i) for i in range(BATCH_SIZE + 5)] + [memory(900, scope=("project", "repo"))]
    vectors = {m.id: [1.0, float(i)] for i, m in enumerate(mems)}
    result = batches(mems, vectors)
    assert [len(b) for b in result] == [1, BATCH_SIZE, 5]  # project scope sorts first
    assert all(len({(m.scope_type, m.scope_key) for m in b}) == 1 for b in result)


def test_verdict_keeps_only_valid_decisions():
    batch = [memory(1), memory(2), memory(3, status="confirmed"), memory(4, status="confirmed"), memory(5)]
    raw = "Here you go: " + json.dumps({
        "duplicates": [
            {"keep": 1, "drop": [2, 2, 1, 99, True]},   # repeats, self, out of range, bool
            {"keep": 2, "drop": [5]},                    # 2 was already dropped
        ],
        "noise": [
            {"note": 3, "reason": "confirmed"}, {"note": 4, "reason": "confirmed"},
            {"note": 1, "reason": "kept note"}, {"note": 5, "reason": "one-off detail"},
        ],
    })
    merges, noise = verdict(raw, batch)
    assert [(k.id, d.id) for k, d in merges] == [("m1", "m2")]
    assert [(m.id, r) for m, r in noise] == [("m5", "one-off detail")]
    assert verdict("no json here", batch) is None


def seeded(tmp_path):
    service, store = make_service(tmp_path)
    keep = service.propose(content="User prefers pytest", category="preference", scope_type="user",
                           scope_key="*", confidence=0.7, said_by="assistant")
    dup = service.propose(content="The user likes pytest best", category="preference",
                          scope_type="user", scope_key="*", confidence=0.7, said_by="user")
    noise = service.propose(content="Test count was 212 on Tuesday", category="fact",
                            scope_type="user", scope_key="*", confidence=0.7)
    goal = service.remember("Land an Acme SWE III role", category="goal")  # confirmed
    return service, store, keep, dup, noise, goal


def review_for(batch_prompt, keep, dup, noise, goal):
    """The model's answer in terms of the numbers the prompt gave each note."""
    lines = [line for line in batch_prompt.splitlines() if line.startswith("[")]
    by_text = {line.split(") ", 1)[1]: int(line[1:line.index("]")]) for line in lines}
    return json.dumps({
        "duplicates": [{"keep": by_text[keep.content], "drop": [by_text[dup.content]]}],
        "noise": [{"note": by_text[noise.content], "reason": "one-off count"},
                  {"note": by_text[goal.content], "reason": "should be protected"}],
    })


class ReviewingGenerator:
    def __init__(self, memories):
        self._memories = memories
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return review_for(prompt, *self._memories)


def test_dry_run_changes_nothing_but_reports_and_audits(tmp_path):
    service, store, keep, dup, noise, goal = seeded(tmp_path)
    report = tidy(service, ReviewingGenerator([keep, dup, noise, goal]), apply=False)
    assert [(r["kept"], r["dropped"]) for r in report["merged"]] == [(keep.id, dup.id)]
    assert [r["id"] for r in report["archived"]] == [noise.id]
    assert len(service.active_memories()) == 4
    [entry] = [json.loads(r["detail"]) for r in store.audit_entries() if r["action"] == "tidy"]
    assert entry["applied"] is False and entry["merged"] == [[dup.id, keep.id]]


def test_apply_retires_duplicates_and_noise_reversibly(tmp_path):
    service, store, keep, dup, noise, goal = seeded(tmp_path)
    tidy(service, ReviewingGenerator([keep, dup, noise, goal]), apply=True)

    assert {m.id for m in service.active_memories()} == {keep.id, goal.id}
    assert store.get(dup.id).superseded_by == keep.id
    assert store.get(noise.id).status == "archived"
    kept = store.get(keep.id)
    assert kept.said_by == "user" and kept.confidence > 0.7  # the duplicate's voice and weight carry over
    assert all(m["id"] not in (dup.id, noise.id) for m in service.recall("pytest"))
    actions = [r["action"] for r in store.audit_entries()]
    assert "supersede" in actions and "status:archived" in actions


def test_unusable_review_is_counted_and_changes_nothing(tmp_path):
    service, _, *_ = seeded(tmp_path)
    report = tidy(service, CannedGenerator("sorry, no"), apply=True)
    assert report["failed_batches"] == 1 and len(service.active_memories()) == 4

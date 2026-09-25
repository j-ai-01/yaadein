import json
import math

import numpy as np

from yaadein.service import MemoryService
from yaadein.store import MemoryStore
from yaadein.tidy import BATCH_SIZE, _chain, _loses_detail, batches, tidy, verdict
from yaadein.types import Memory
from yaadein.vector_index import MemoryVectorIndex


SAME = {f"m{i}": [1.0, 0.0] for i in range(10)}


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


def memory(i, category="fact", status="proposed", scope=("user", "*"), content=None):
    return Memory(id=f"m{i}", content=content or f"note {i}", category=category,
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


def test_goals_are_reviewed_together_first_across_scopes():
    mems = [memory(1), memory(2, category="goal"), memory(3, category="goal", scope=("project", "repo"))]
    result = batches(mems, {m.id: [1.0, 0.0] for m in mems})
    assert [[m.id for m in b] for b in result][0] == ["m2", "m3"]
    assert [m.id for m in result[1]] == ["m1"]


def test_a_merge_never_hides_a_name_or_number():
    def note(text):
        return Memory(id=text, content=text, category="goal", scope_type="user", scope_key="*")
    globex = note("Land a suitable SDE2+ engineering role at Globex or Initech")
    acme = note("The user wants to land a Software Engineer III role in Payments at Acme, Springfield.")
    assert _loses_detail(globex, acme)
    ac = note("The user needs a 27 inch 4K monitor under 500 dollars")
    assert _loses_detail(note("The user needs a monitor"), ac)
    assert not _loses_detail(note("User prefers pytest over unittest"), note("The user likes pytest best"))
    raw = json.dumps({"duplicates": [{"keep": 1, "drop": [2]}]})
    assert verdict(raw, [globex, acme], {globex.id: [1, 0], acme.id: [1, 0]})[0] == []


def test_nothing_is_relabelled_into_a_goal():
    raw = json.dumps({"relabel": [{"note": 1, "kind": "goal"}]})
    assert verdict(raw, [memory(1, category="decision")], {})[2] == []


def test_verdict_keeps_only_valid_decisions():
    same = "the user prefers pytest"
    batch = [memory(1, content=same), memory(2, content=same), memory(3, status="confirmed"),
             memory(4, status="confirmed"), memory(5)]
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
    merges, noise, relabels = verdict(raw, batch, SAME)
    assert [(k.id, d.id) for k, d in merges] == [("m1", "m2")]
    assert [(m.id, r) for m, r in noise] == [("m5", "one-off detail")]
    assert relabels == []
    assert verdict("no json here", batch, SAME) is None


def test_relabel_needs_a_real_new_kind_and_one_change_per_note():
    batch = [memory(1, category="goal"), memory(2, category="goal"), memory(3, category="goal"),
             memory(4, category="goal", status="confirmed"), memory(5, category="goal")]
    raw = json.dumps({
        "noise": [{"note": 5, "reason": "one-off task"}],
        "relabel": [
            {"note": 1, "kind": "decision"}, {"note": 2, "kind": "opinion"},
            {"note": 3, "kind": "goal"}, {"note": 4, "kind": "decision"}, {"note": 5, "kind": "fact"},
        ],
    })
    _, noise, relabels = verdict(raw, batch, SAME)
    assert [m.id for m, _ in noise] == ["m5"]
    assert [(m.id, kind) for m, kind in relabels] == [("m1", "decision")]


def test_a_merge_needs_the_notes_to_be_close_in_meaning():
    a, b = memory(1, content="the user prefers pytest"), memory(2, content="the user prefers pytest")
    raw = json.dumps({"duplicates": [{"keep": 1, "drop": [2]}]})
    assert len(verdict(raw, [a, b], {"m1": [1, 0], "m2": [1, 0]})[0]) == 1
    assert verdict(raw, [a, b], {"m1": [1, 0], "m2": [0.6, 0.8]})[0] == []  # cosine 0.6
    assert verdict(raw, [a, b], {"m1": [1, 0]})[0] == [], "no vector, no merge"


def seeded(tmp_path):
    service, store = make_service(tmp_path)
    keep = service.propose(content="User prefers pytest", category="preference", scope_type="user",
                           scope_key="*", confidence=0.7, said_by="assistant")
    dup = service.propose(content="The user likes pytest best", category="preference",
                          scope_type="user", scope_key="*", confidence=0.7, said_by="user")
    noise = service.propose(content="Test count was 212 on Tuesday", category="fact",
                            scope_type="user", scope_key="*", confidence=0.7)
    goal = service.remember("Land an Acme SWE III role", category="goal")  # confirmed
    task = service.propose(content="Each graph node gets exactly one person", category="goal",
                           scope_type="user", scope_key="*", confidence=0.8, said_by="user")
    return service, store, keep, dup, noise, goal, task


def review_for(batch_prompt, keep, dup, noise, goal, task):
    """The model's answer in terms of the numbers this batch's prompt gave each note."""
    lines = [line for line in batch_prompt.splitlines() if line.startswith("[")]
    n = {line.split(") ", 1)[1]: int(line[1:line.index("]")]) for line in lines}
    answer = {"duplicates": [], "noise": [], "relabel": []}
    if keep.content in n:
        answer["duplicates"].append({"keep": n[keep.content], "drop": [n[dup.content]]})
        answer["noise"].append({"note": n[noise.content], "reason": "one-off count"})
    if goal.content in n:
        answer["noise"].append({"note": n[goal.content], "reason": "should be protected"})
        answer["relabel"].append({"note": n[task.content], "kind": "decision"})
    return json.dumps(answer)


class ReviewingGenerator:
    def __init__(self, memories):
        self._memories = memories
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return review_for(prompt, *self._memories)


def test_dry_run_changes_nothing_but_reports_and_audits(tmp_path):
    service, store, keep, dup, noise, goal, task = seeded(tmp_path)
    report = tidy(service, ReviewingGenerator([keep, dup, noise, goal, task]), apply=False)
    assert [(r["kept"], r["dropped"]) for r in report["merged"]] == [(keep.id, dup.id)]
    assert [r["id"] for r in report["archived"]] == [noise.id]
    assert [(r["id"], r["to"]) for r in report["relabelled"]] == [(task.id, "decision")]
    assert len(service.active_memories()) == 5 and store.get(task.id).category == "goal"
    entries = [json.loads(r["detail"]) for r in store.audit_entries() if r["action"] == "tidy"]
    assert [e["applied"] for e in entries] == [False, False]
    assert [e["merged"] for e in entries] == [[], [[dup.id, keep.id]]]  # goals batch first


def test_apply_retires_duplicates_and_noise_reversibly(tmp_path):
    service, store, keep, dup, noise, goal, task = seeded(tmp_path)
    tidy(service, ReviewingGenerator([keep, dup, noise, goal, task]), apply=True)

    assert {m.id for m in service.active_memories()} == {keep.id, goal.id, task.id}
    assert store.get(task.id).category == "decision" and store.get(goal.id).category == "goal"
    assert store.get(dup.id).superseded_by == keep.id
    assert store.get(noise.id).status == "archived"
    kept = store.get(keep.id)
    assert kept.said_by == "user" and kept.confidence > 0.7  # the duplicate's voice and weight carry over
    assert all(m["id"] not in (dup.id, noise.id) for m in service.recall("pytest"))
    actions = [r["action"] for r in store.audit_entries()]
    assert {"supersede", "status:archived", "category:decision"} <= set(actions)


def test_unusable_review_is_counted_and_changes_nothing(tmp_path):
    service, _, *_ = seeded(tmp_path)
    report = tidy(service, CannedGenerator("sorry, no"), apply=True)
    assert report["failed_batches"] == report["batches"] == 2 and len(service.active_memories()) == 5


def test_applying_a_reviewed_report_applies_exactly_it_and_skips_what_changed(tmp_path):
    from yaadein.tidy import apply_report

    service, store, keep, dup, noise, goal, task = seeded(tmp_path)
    report = tidy(service, ReviewingGenerator([keep, dup, noise, goal, task]), apply=False)
    report["archived"].append({"id": goal.id, "reason": "confirmed, must be skipped"})
    service.relabel(task.id, "preference", "changed after the dry run")

    done = apply_report(service, report, "tidy-test-dry-run.json")

    assert done == {"merged": 1, "archived": 1, "relabelled": 0, "skipped": 2}
    assert store.get(dup.id).superseded_by == keep.id and store.get(noise.id).status == "archived"
    assert store.get(goal.id).status == "confirmed" and store.get(task.id).category == "preference"

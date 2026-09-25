from config import MEMORY_MAX_PER_SESSION
from yaadein.gates import apply_gates
from yaadein.types import Candidate

TRANSCRIPT = "USER: I prefer pytest over unittest because less boilerplate\nASSISTANT: Noted."


def cand(**overrides):
    base = dict(
        content="User prefers pytest over unittest",
        category="preference", scope="user", confidence=0.9,
        evidence_quote="I prefer pytest over unittest",
    )
    base.update(overrides)
    return Candidate(**base)


def kept(candidates, transcript=TRANSCRIPT):
    return apply_gates(candidates, transcript)[0]


def reasons(candidates, transcript=TRANSCRIPT):
    return [reason for _, reason in apply_gates(candidates, transcript)[1]]


def test_grounded_valid_candidate_survives():
    assert len(kept([cand()])) == 1


def test_hallucinated_evidence_rejected():
    c = cand(evidence_quote="I love unittest dearly")
    assert kept([c]) == [] and reasons([c]) == ["grounding"]


def test_grounding_is_whitespace_and_case_insensitive():
    c = cand(evidence_quote="i PREFER pytest   over unittest")
    assert len(kept([c])) == 1


def test_invalid_category_rejected():
    assert reasons([cand(category="opinion")]) == ["category"]


def test_low_confidence_rejected():
    assert reasons([cand(confidence=0.3)]) == ["confidence"]


def test_too_short_content_rejected():
    assert reasons([cand(content="pytest")]) == ["length"]


def test_batch_deduped_on_normalized_content():
    dupes = [cand(), cand(content="user prefers PYTEST over unittest")]
    assert len(kept(dupes)) == 1 and reasons(dupes) == ["duplicate"]


def test_budget_keeps_highest_confidence_and_records_the_rest():
    many = [
        cand(content=f"Distinct durable fact number {i} about pytest", confidence=0.6 + i * 0.01,
             evidence_quote="I prefer pytest over unittest")
        for i in range(MEMORY_MAX_PER_SESSION + 3)
    ]
    survivors, rejected = apply_gates(many, TRANSCRIPT)
    assert len(survivors) == MEMORY_MAX_PER_SESSION
    assert survivors[0].confidence >= survivors[-1].confidence
    assert [reason for _, reason in rejected] == ["cap"] * 3
    assert max(c.confidence for c, _ in rejected) <= survivors[-1].confidence


def test_goal_category_accepted():
    assert len(kept([cand(category="goal", content="User is buying a lakeside apartment")])) == 1


MARKDOWN = (
    "ASSISTANT: **Subagent-Driven (recommended)** — fresh implementer per task. "
    "Fixed by threading `runId` into both `dedupeKey` strings. "
    "I\u2019d buy it directly from [NIC.md](https://www.nic.md/), the official .md registry."
)


def test_grounding_ignores_markdown_and_punctuation():
    for quote in [
        "Subagent-Driven (recommended) - fresh implementer per task",
        "Fixed by threading runId into both dedupeKey strings.",
        "I'd buy it directly from NIC.md, the official .md registry",
    ]:
        assert len(kept([cand(evidence_quote=quote)], MARKDOWN)) == 1, quote


def test_quote_shortened_with_ellipsis_is_grounded_when_pieces_appear_in_order():
    in_order = "fresh implementer per task... the official .md registry"
    assert len(kept([cand(evidence_quote=in_order)], MARKDOWN)) == 1
    assert len(kept([cand(evidence_quote="fresh implementer\u2026 dedupeKey strings")], MARKDOWN)) == 1
    reversed_order = "the official .md registry... fresh implementer per task"
    assert reasons([cand(evidence_quote=reversed_order)], MARKDOWN) == ["grounding"]
    one_piece_invented = "fresh implementer per task... we always ship on Fridays"
    assert reasons([cand(evidence_quote=one_piece_invented)], MARKDOWN) == ["grounding"]


def test_grounding_matches_whole_words_only():
    assert reasons([cand(evidence_quote="test over unit")]) == ["grounding"]
    assert reasons([cand(evidence_quote="...")]) == ["grounding"]


TYPOS = (
    "USER: i need a 3d Plkan so that OI can s see. how trhe linkgs are plaxed\n"
    "ASSISTANT: One command rebuilds both:\n```bash\npython3 ~/Documents/report/source/build_report_merged.py\n```"
)


def test_quote_may_drop_a_stray_word_but_never_change_one():
    tidied_typo = "i need a 3d Plkan so that OI can see. how trhe linkgs are plaxed"
    code_label_dropped = "One command rebuilds both: python3 ~/Documents/report/source/build_report_merged.py"
    assert len(kept([cand(evidence_quote=tidied_typo)], TYPOS)) == 1
    assert len(kept([cand(evidence_quote=code_label_dropped)], TYPOS)) == 1
    changed_word = "i need a 3d Plkan so that OI can s view. how trhe linkgs are plaxed"
    added_word = "i need a big 3d Plkan so that OI can s see. how trhe linkgs are plaxed"
    assert reasons([cand(evidence_quote=changed_word)], TYPOS) == ["grounding"]
    assert reasons([cand(evidence_quote=added_word)], TYPOS) == ["grounding"]


def test_short_quotes_must_match_exactly():
    assert reasons([cand(evidence_quote="I prefer pytest unittest")]) == ["grounding"]

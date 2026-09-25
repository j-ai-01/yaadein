"""Quality gates the extractor's raw LLM candidates must pass before becoming
memories: this is the hallucination defense for the pipeline. Enforces
grounding (the evidence quote must appear word for word in the transcript),
a confidence floor, valid category/scope, content length bounds, in-batch
de-duplication, and a per-window budget.
"""

import re
from typing import List, Optional, Tuple

from config import MEMORY_CONFIDENCE_FLOOR, MEMORY_MAX_PER_SESSION
from yaadein.types import Candidate

VALID_CATEGORIES = {"preference", "goal", "decision", "fact", "gotcha"}
VALID_SCOPES = {"user", "project"}
_MIN_CONTENT_CHARS = 10
_MAX_CONTENT_CHARS = 300
_ELLIPSIS = re.compile(r"\.\.\.|…")
_WORD = re.compile(r"[^\W_]+")
_LINK_TARGET = re.compile(r"\]\([^)\s]*\)")  # the "(url)" of a Markdown [text](url)


def _words(text: str) -> List[str]:
    """The text's words, lowercased: grounding and dedup ignore case,
    whitespace, punctuation and Markdown (`code`, **bold**, links)."""
    return _WORD.findall(_LINK_TARGET.sub(" ", text.lower()))


def _find(piece: List[str], words: List[str], start: int) -> Optional[int]:
    """Index just past the first place, at or after `start`, where every word
    of `piece` appears in order within a span at most one word per ten longer:
    the model may drop a stray word when quoting (a typo it tidied, a code
    block's label) but never change or add one. None when it isn't there."""
    slack = len(piece) // 10
    for i in range(start, len(words)):
        if words[i] != piece[0]:
            continue
        j, k, limit = i, 0, min(len(words), i + len(piece) + slack)
        while j < limit and k < len(piece):
            if words[j] == piece[k]:
                k += 1
            j += 1
        if k == len(piece):
            return j
    return None


def _grounded(quote: str, transcript_words: List[str]) -> bool:
    """Whether the evidence quote appears in the transcript word for word (see
    _find). A quote the model shortened with "..." counts when every piece
    appears, in order, so a real quote is never mistaken for an invented one."""
    pieces = [piece for piece in map(_words, _ELLIPSIS.split(quote)) if piece]
    if not pieces:
        return False
    position = 0
    for piece in pieces:
        position = _find(piece, transcript_words, position)
        if position is None:
            return False
    return True


def _rejection(candidate: Candidate, transcript_words: List[str]) -> Optional[str]:
    """The first gate this candidate fails, or None when it passes them all."""
    if candidate.category not in VALID_CATEGORIES:
        return "category"
    if candidate.scope not in VALID_SCOPES:
        return "scope"
    if candidate.confidence < MEMORY_CONFIDENCE_FLOOR:
        return "confidence"
    if not (_MIN_CONTENT_CHARS <= len(candidate.content) <= _MAX_CONTENT_CHARS):
        return "length"
    if not _grounded(candidate.evidence_quote, transcript_words):
        return "grounding"  # hallucinated evidence
    return None


def apply_gates(
    candidates: List[Candidate], transcript: str
) -> Tuple[List[Candidate], List[Tuple[Candidate, str]]]:
    """Filter and cap raw extraction candidates. Returns (survivors, rejected):
    survivors are the top MEMORY_MAX_PER_SESSION by confidence that passed
    every gate and aren't in-batch duplicates; rejected pairs each dropped
    candidate with the gate that dropped it, so every drop is traceable."""
    transcript_words = _words(transcript)
    survivors, rejected, seen = [], [], set()
    for candidate in candidates:
        reason = _rejection(candidate, transcript_words)
        if reason is None:
            key = " ".join(_words(candidate.content))
            if key in seen:
                reason = "duplicate"
            seen.add(key)
        if reason:
            rejected.append((candidate, reason))
        else:
            survivors.append(candidate)
    survivors.sort(key=lambda c: c.confidence, reverse=True)
    rejected += [(c, "cap") for c in survivors[MEMORY_MAX_PER_SESSION:]]
    return survivors[:MEMORY_MAX_PER_SESSION], rejected

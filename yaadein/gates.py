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


def _words(text: str) -> str:
    """The text's words, lowercased and single-spaced: grounding and dedup
    ignore case, whitespace, punctuation and Markdown (`code`, **bold**, links)."""
    return " ".join(_WORD.findall(_LINK_TARGET.sub(" ", text.lower())))


def _grounded(quote: str, transcript_words: str) -> bool:
    """Whether the evidence quote appears word for word in the transcript. A
    quote the model shortened with "..." counts when every piece appears, in
    order, so a real quote is never mistaken for an invented one."""
    pieces = [piece for piece in map(_words, _ELLIPSIS.split(quote)) if piece]
    if not pieces:
        return False
    haystack = f" {transcript_words} "
    position = 0
    for piece in pieces:
        found = haystack.find(f" {piece} ", position)
        if found == -1:
            return False
        position = found + len(piece) + 1
    return True


def _rejection(candidate: Candidate, transcript_words: str) -> Optional[str]:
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
            key = _words(candidate.content)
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

"""Secret scrubbing applied to transcript text BEFORE it is ever sent to an
LLM for distillation. Combines the exact values of the daemon's own secret
environment variables, known-pattern matching (key/token formats), and a
high-entropy fallback for anything pattern matching misses. Tuned
deliberately toward false positives over false negatives: a secret leaking
into an LLM prompt is worse than some harmless text getting redacted.
"""

import math
import os
import re

_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
     "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk[-_](?:live|test|proj)[-_][A-Za-z0-9_\-]{6,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{16,}=*"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)\b([\w-]*(?:api[_-]?key|token|secret|password|passwd|authorization)[\w-]*)(\s*[:=]\s*)([^\s,;]+)"),
     r"\1\2[REDACTED]"),
    # Long hex strings (many API keys, e.g. Serper's 40-hex keys). The entropy
    # fallback below can never catch these: hex entropy tops out at exactly 4.0.
    # Also hides git SHAs and content hashes, which is an acceptable loss.
    (re.compile(r"\b[0-9a-fA-F]{32,}\b"), "[REDACTED_HEX]"),
]

# Environment variables whose values are secrets by name (API keys the daemon
# was started with, e.g. OPENROUTER_API_KEY). A key pasted into a chat is
# removed by exact value even when it has no recognizable shape.
_SECRET_ENV_NAME = re.compile(r"(?i)(key|token|secret|password|passwd|credential)")


def _environment_secrets() -> list[str]:
    """Values of this process's secret-named environment variables, longest
    first so a value containing another is replaced whole. Short values are
    skipped: they'd match ordinary words."""
    values = {value for name, value in os.environ.items() if _SECRET_ENV_NAME.search(name) and len(value) >= 12}
    return sorted(values, key=len, reverse=True)

_CANDIDATE_TOKEN = re.compile(r"\S{28,}")


def _entropy(s: str) -> float:
    """Shannon entropy of `s` in bits per character, used to flag
    random-looking (likely secret) tokens that pattern matching missed."""
    counts = {c: s.count(c) for c in set(s)}
    return -sum((n / len(s)) * math.log2(n / len(s)) for n in counts.values())


# Note: this entropy fallback will sometimes redact benign high-entropy strings
# (e.g. base64-encoded prose, hashes, or random-looking identifiers). That's an
# intentional, conservative tradeoff for this module: since redact() runs before
# an LLM ever sees the transcript, a false negative (a real secret slipping
# through) is a security failure, while a false positive (over-redacting
# harmless text) only costs some readability. When in doubt, redact.
def _looks_like_secret(token: str) -> bool:
    """High-entropy fallback check: a long alphanumeric token not shaped like a
    path/URL, with entropy above the threshold, is treated as a likely secret."""
    if "/" in token or "\\" in token:
        return False  # paths and URLs
    has_digit = any(c.isdigit() for c in token)
    has_alpha = any(c.isalpha() for c in token)
    return has_digit and has_alpha and _entropy(token) > 4.0


def redact(text: str) -> str:
    """Scrub `text` of the daemon's own secret values, known secret formats
    (keys, tokens, bearer auth, key=value credential assignments, long hex),
    then sweep remaining long tokens through the entropy heuristic. Call this
    on every transcript before it reaches an LLM."""
    for value in _environment_secrets():
        text = text.replace(value, "[REDACTED_ENV_SECRET]")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return _CANDIDATE_TOKEN.sub(
        lambda m: "[REDACTED_HIGH_ENTROPY]" if _looks_like_secret(m.group()) else m.group(),
        text,
    )

"""Advanced data governance helpers (PII, toxicity, semantic dedup)."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Sequence, Tuple

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-\s]?)?(?:\(?\d{3}\)?[-\s]?)\d{3}[-\s]?\d{4}\b")
_ID_RE = re.compile(r"\b\d{15,18}[0-9Xx]?\b")

_TOXIC_WORDS = {
    "kill",
    "hate",
    "idiot",
    "stupid",
    "trash",
    "garbage",
}


def detect_pii_spans(text: str) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    for match in _EMAIL_RE.finditer(text):
        spans.append((match.start(), match.end(), "email"))
    for match in _PHONE_RE.finditer(text):
        spans.append((match.start(), match.end(), "phone"))
    for match in _ID_RE.finditer(text):
        spans.append((match.start(), match.end(), "id_number"))
    spans.sort(key=lambda item: (item[0], item[1]))
    return spans


def toxicity_score(text: str) -> float:
    tokens = [tok.strip(".,!?;:\"'()[]{}").lower() for tok in text.split()]
    tokens = [tok for tok in tokens if tok]
    if not tokens:
        return 0.0
    hits = sum(1 for tok in tokens if tok in _TOXIC_WORDS)
    return float(hits) / float(len(tokens))


def _token_ngrams(text: str, n: int = 3) -> set[str]:
    normalized = " ".join(text.lower().split())
    tokens = normalized.split()
    if len(tokens) < n:
        return {normalized} if normalized else set()
    out: set[str] = set()
    for idx in range(0, len(tokens) - n + 1):
        out.add(" ".join(tokens[idx : idx + n]))
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union > 0 else 0.0


def drop_semantic_duplicates(
    records: Sequence[Dict[str, Any]],
    *,
    text_getter: Callable[[Dict[str, Any]], str],
    similarity_threshold: float = 0.95,
    ngram_size: int = 3,
) -> Tuple[List[Dict[str, Any]], int]:
    kept: List[Dict[str, Any]] = []
    signatures: List[set[str]] = []
    removed = 0
    for row in records:
        text = text_getter(row).strip()
        if not text:
            kept.append(row)
            signatures.append(set())
            continue
        sig = _token_ngrams(text, n=ngram_size)
        dup = False
        for existing in signatures:
            if _jaccard(sig, existing) >= similarity_threshold:
                dup = True
                break
        if dup:
            removed += 1
            continue
        kept.append(row)
        signatures.append(sig)
    return kept, removed


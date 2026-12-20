"""Keyword search: tokenizer, BM25 and rank fusion.

Chinese text becomes overlapping character bigrams, which matches words
without a segmentation dictionary. Identifiers common in manufacturing
(CNC-02, 42CrMo, QR-2026-031, M8x1.25) are kept whole and also split into
parts, so both "QR-2026-031" and "2026-031" find the document. Full-width
characters are normalized first (ＣＮＣ－０２ -> cnc-02).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Iterable

_CJK = "\u3400-\u4dbf\u4e00-\u9fff"
_TOKEN = re.compile(rf"[a-z0-9]+(?:[-_./][a-z0-9]+)*|[{_CJK}]+")
_PARTS = re.compile(r"[-_./]")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i in is it its "
    "me my no not of on or so that the this to was what when where which who "
    "why will with you your".split()
)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in _TOKEN.findall(normalize(text)):
        if "\u3400" <= tok[0] <= "\u9fff":
            if len(tok) == 1:
                tokens.append(tok)
            else:
                tokens.extend(tok[i:i + 2] for i in range(len(tok) - 1))
        elif tok not in _STOPWORDS:
            tokens.append(tok)
            parts = [p for p in _PARTS.split(tok) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class BM25:
    """Okapi BM25: term frequency weighted by rarity (IDF), normalized by length."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.freqs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / len(docs)) if docs else 0.0
        df = Counter(term for d in docs for term in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        result = []
        for freq, length in zip(self.freqs, self.lengths):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            for term in query:
                tf = freq.get(term)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            result.append(score)
        return result


def reciprocal_rank_fusion(rankings: Iterable[list[str]], k: int = 60) -> list[str]:
    """Merge ranked id lists: each list adds 1 / (k + rank) to an id's score."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)

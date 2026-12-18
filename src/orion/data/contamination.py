"""Benchmark contamination detection by n-gram overlap (GPT-3 / Llama-2 style).

Benchmark test items are normalised (lowercase, punctuation removed) and indexed as word
n-grams (default 13, as in Brown et al. 2020; 8 for short items). A training document is
flagged when it shares at least ``min_overlap`` n-grams with any single benchmark item, or
contains a normalised benchmark item verbatim (catches items shorter than n words).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field


def normalize_for_overlap(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


@dataclass
class ContaminationHit:
    doc_id: str
    benchmark: str
    item_id: str
    overlapping_ngrams: int
    exact_substring: bool


@dataclass
class ContaminationIndex:
    n: int = 13
    min_overlap: int = 1
    index: dict[tuple[str, ...], set[tuple[str, str]]] = field(default_factory=lambda: defaultdict(set))
    items: dict[tuple[str, str], str] = field(default_factory=dict)
    _short_items: set[tuple[str, str]] = field(default_factory=set)

    def add_benchmark(self, benchmark: str, items: Iterable[tuple[str, str]]) -> None:
        """``items``: ``(item_id, text)`` pairs, e.g. GSM8K test questions."""
        for item_id, text in items:
            words = normalize_for_overlap(text)
            key = (benchmark, item_id)
            self.items[key] = " ".join(words)
            if len(words) < self.n:
                self._short_items.add(key)
            for g in ngrams(words, self.n):
                self.index[g].add(key)

    def check(self, doc_id: str, text: str) -> list[ContaminationHit]:
        words = normalize_for_overlap(text)
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for g in ngrams(words, self.n):
            for key in self.index.get(g, ()):
                counts[key] += 1
        joined = " " + " ".join(words) + " "
        hits = []
        # Exact-substring test only where n-grams cannot see the item (shorter than n words)
        # or where n-grams already matched: O(#candidates) instead of O(#items) per document.
        candidates = set(counts) | self._short_items
        for key in candidates:
            norm = self.items[key]
            exact = len(norm.split()) >= 5 and f" {norm} " in joined
            c = counts.get(key, 0)
            if c >= self.min_overlap or exact:
                hits.append(ContaminationHit(doc_id, key[0], key[1], c, exact))
        return hits

    def report(self, docs: Iterable[tuple[str, str]]) -> dict[str, object]:
        """Summary over a corpus: flagged docs and contaminated benchmark items per benchmark."""
        flagged: list[str] = []
        per_bench: dict[str, set[str]] = defaultdict(set)
        n_docs = 0
        for doc_id, text in docs:
            n_docs += 1
            hits = self.check(doc_id, text)
            if hits:
                flagged.append(doc_id)
                for h in hits:
                    per_bench[h.benchmark].add(h.item_id)
        n_items: dict[str, int] = defaultdict(int)
        for bench, _ in self.items:
            n_items[bench] += 1
        return {
            "n_docs": n_docs,
            "flagged_docs": flagged,
            "contaminated_items": {b: sorted(v) for b, v in per_bench.items()},
            "contamination_rate": {b: len(per_bench.get(b, ())) / n for b, n in n_items.items()},
        }

r"""MinHash + LSH near-duplicate detection (Broder 1997; Leskovec et al., *Mining of Massive
Datasets*, ch. 3), implemented with NumPy.

For shingle sets A, B: :math:`P[\min h(A) = \min h(B)] = J(A, B)` for a random permutation h.
With ``num_perm = b * r`` hash functions split into ``b`` bands of ``r`` rows, two documents
become candidates with probability :math:`1 - (1 - J^r)^b` (an S-curve whose threshold is
about :math:`(1/b)^{1/r}`). Candidates are then confirmed with the MinHash Jaccard estimate.

Hash family: :math:`h_i(x) = (a_i x + b_i) \bmod p` with the Mersenne prime
:math:`p = 2^{61}-1`, computed exactly in Python integers would be slow, so we use
:math:`p = 2^{31}-1` and 31-bit base hashes, keeping every product below :math:`2^{62}`.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

_P = np.uint64((1 << 31) - 1)
_MAX = np.uint64((1 << 31) - 1)


def shingles(text: str, n: int = 5) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _base_hashes(items: Iterable[str]) -> np.ndarray:
    vals = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") for s in items]
    return (np.array(vals, dtype=np.uint64) % _P).astype(np.uint64)


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, int(_P), size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, int(_P), size=num_perm, dtype=np.uint64)

    def signature(self, shingle_set: set[str]) -> np.ndarray:
        if not shingle_set:
            return np.full(self.num_perm, _MAX, dtype=np.uint64)
        x = _base_hashes(shingle_set)  # (S,)
        h = (np.outer(x, self.a) + self.b) % _P  # (S, num_perm), all < 2^62: no overflow
        return h.min(axis=0)


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)  # keep the earliest document as root


def near_duplicate_clusters(
    texts: Sequence[str],
    threshold: float = 0.8,
    num_perm: int = 128,
    bands: int = 16,
    ngram: int = 5,
    seed: int = 0,
) -> list[int]:
    """Return, for every document, the index of its cluster representative (earliest doc).

    ``keep = [i for i, r in enumerate(reps) if r == i]`` gives the deduplicated set.
    """
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    rows = num_perm // bands
    mh = MinHasher(num_perm, seed)
    sigs = np.stack([mh.signature(shingles(t, ngram)) for t in texts]) if texts else np.zeros((0, num_perm))
    uf = _UnionFind(len(texts))
    for b in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i in range(len(texts)):
            buckets[sigs[i, b * rows : (b + 1) * rows].tobytes()].append(i)
        for members in buckets.values():
            first = members[0]
            for other in members[1:]:
                if estimate_jaccard(sigs[first], sigs[other]) >= threshold:
                    uf.union(first, other)
    return [uf.find(i) for i in range(len(texts))]


def lsh_candidate_probability(j: float, bands: int, rows: int) -> float:
    return 1.0 - (1.0 - j**rows) ** bands

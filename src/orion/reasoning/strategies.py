"""Inference-time reasoning strategies: greedy, self-consistency, best-of-N, adaptive
self-consistency, candidate ranking. Model-agnostic: they consume a ``Sampler``.

Compute is reported for every decision (samples and generated tokens), so accuracy gains can
be compared at equal cost.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Candidate:
    text: str
    n_tokens: int = 0
    logprob: float = 0.0  # sum of token log-probabilities

    @property
    def mean_logprob(self) -> float:
        return self.logprob / max(1, self.n_tokens)


class Sampler(Protocol):
    def __call__(self, prompt: str, n: int, temperature: float) -> list[Candidate]: ...


@dataclass
class Decision:
    answer: str | None
    candidates: list[Candidate]
    scores: dict[str, float] = field(default_factory=dict)
    n_samples: int = 0
    n_tokens: int = 0
    strategy: str = ""


Extractor = Callable[[str], str | None]
Canonicalizer = Callable[[str | None], str | None]


def _identity(x: str | None) -> str | None:
    return x


def majority_vote(
    answers: Sequence[str | None],
    canonical: Canonicalizer = _identity,
    weights: Sequence[float] | None = None,
) -> tuple[str | None, dict[str, float]]:
    """Weighted plurality over canonicalised answers; ``None`` answers abstain.
    Ties are broken by first occurrence (deterministic)."""
    tally: dict[str, float] = defaultdict(float)
    first: dict[str, int] = {}
    rep: dict[str, str] = {}
    for i, a in enumerate(answers):
        c = canonical(a)
        if c is None or a is None:
            continue
        tally[c] += weights[i] if weights is not None else 1.0
        first.setdefault(c, i)
        rep.setdefault(c, a)
    if not tally:
        return None, {}
    best = max(tally, key=lambda k: (tally[k], -first[k]))
    total = sum(tally.values())
    return rep[best], {rep[k]: v / total for k, v in tally.items()}


def greedy(sampler: Sampler, prompt: str, extract: Extractor) -> Decision:
    c = sampler(prompt, 1, 0.0)
    return Decision(extract(c[0].text), c, n_samples=1, n_tokens=c[0].n_tokens, strategy="greedy")


def self_consistency(
    sampler: Sampler,
    prompt: str,
    extract: Extractor,
    n: int = 8,
    temperature: float = 0.7,
    canonical: Canonicalizer = _identity,
) -> Decision:
    """Wang et al. 2023: sample n reasoning paths, return the most frequent final answer."""
    cands = sampler(prompt, n, temperature)
    ans, shares = majority_vote([extract(c.text) for c in cands], canonical)
    return Decision(ans, cands, shares, n, sum(c.n_tokens for c in cands), f"self_consistency@{n}")


def best_of_n(
    sampler: Sampler,
    prompt: str,
    extract: Extractor,
    score: Callable[[Candidate], float],
    n: int = 8,
    temperature: float = 0.7,
) -> Decision:
    """Return the answer of the highest-scoring candidate (verifier, reward model, or
    mean log-prob). With an *oracle* scorer this equals pass@n and is only an upper bound."""
    cands = sampler(prompt, n, temperature)
    scores = [score(c) for c in cands]
    best = max(range(n), key=lambda i: scores[i])
    return Decision(
        extract(cands[best].text),
        cands,
        {"best_score": scores[best]},
        n,
        sum(c.n_tokens for c in cands),
        f"best_of_{n}",
    )


def rank_candidates(
    candidates: Sequence[Candidate],
    extract: Extractor,
    canonical: Canonicalizer = _identity,
    verifier: Callable[[Candidate], float] | None = None,
    w_vote: float = 1.0,
    w_logprob: float = 0.5,
    w_verifier: float = 1.0,
) -> list[tuple[str | None, float]]:
    """Rank distinct answers by a linear combination of vote share, mean log-prob of their
    best supporting sample and (optionally) a verifier score in [0, 1]."""
    answers = [extract(c.text) for c in candidates]
    _, shares = majority_vote(answers, canonical)
    by_answer: dict[str | None, list[Candidate]] = defaultdict(list)
    keymap: dict[str | None, str | None] = {}
    for a, c in zip(answers, candidates, strict=True):
        k = canonical(a)
        keymap.setdefault(k, a)
        by_answer[k].append(c)
    ranked = []
    for k, cs in by_answer.items():
        if k is None:
            continue
        a = keymap[k]
        s = w_vote * shares.get(a or "", 0.0) + w_logprob * max(c.mean_logprob for c in cs)
        if verifier is not None:
            s += w_verifier * max(verifier(c) for c in cs)
        ranked.append((a, s))
    return sorted(ranked, key=lambda t: -t[1])


def prob_leader_is_majority(v1: int, v2: int) -> float:
    """P(p1 > p2) under a uniform prior when the two leading answers have v1, v2 votes,
    restricted to those two: X ~ Beta(v1+1, v2+1), P(X > 1/2) = P(Bin(v1+v2+1, 1/2) <= v1)."""
    n = v1 + v2 + 1
    return sum(math.comb(n, i) for i in range(v1 + 1)) / 2**n


def adaptive_self_consistency(
    sampler: Sampler,
    prompt: str,
    extract: Extractor,
    max_samples: int = 16,
    batch: int = 2,
    min_samples: int = 3,
    confidence: float = 0.95,
    temperature: float = 0.7,
    canonical: Canonicalizer = _identity,
) -> Decision:
    """Adaptive-Consistency (Aggarwal et al. 2023): keep sampling until the leading answer is
    the majority with posterior probability >= ``confidence`` or the budget is exhausted."""
    cands: list[Candidate] = []
    while len(cands) < max_samples:
        cands += sampler(prompt, min(batch, max_samples - len(cands)), temperature)
        if len(cands) < min_samples:
            continue
        counts = Counter(c for c in (canonical(extract(x.text)) for x in cands) if c is not None)
        top = counts.most_common(2) + [("", 0)]
        if top[0][1] > 0 and prob_leader_is_majority(top[0][1], top[1][1]) >= confidence:
            break
    ans, shares = majority_vote([extract(c.text) for c in cands], canonical)
    return Decision(ans, cands, shares, len(cands), sum(c.n_tokens for c in cands), "adaptive_sc")

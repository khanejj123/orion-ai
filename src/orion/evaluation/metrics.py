"""Evaluation metrics with statistical uncertainty.

* ``pass_at_k``: unbiased estimator of Chen et al. 2021, :math:`1 - \\binom{n-c}{k}/\\binom{n}{k}`.
* ``wilson_interval``: binomial CI, well-behaved for small n and accuracies near 0 or 1.
* ``bootstrap_ci``: percentile bootstrap for any statistic of per-item scores.
* ``paired_bootstrap_diff`` / ``mcnemar_exact``: compare two systems *on the same items*
  (baseline vs fine-tuned). Paired tests are far more sensitive than comparing two CIs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def accuracy(correct: Sequence[bool]) -> float:
    return float(np.mean(correct)) if len(correct) else float("nan")


def pass_at_k(n: int, c: int, k: int) -> float:
    if n < k:
        raise ValueError("need n >= k samples")
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def mean_pass_at_k(samples_correct: Sequence[Sequence[bool]], k: int) -> float:
    return float(np.mean([pass_at_k(len(s), int(sum(s)), k) for s in samples_correct]))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    stats = np.array([stat(arr[i]) for i in idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_boot: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Mean(b - a) with a 95% CI and the one-sided bootstrap p-value of ``b <= a``."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("paired comparison needs the same items in the same order")
    d = y - x
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "p_value_b_not_better": float(np.mean(means <= 0)),
    }


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float]:
    """Exact two-sided McNemar test on discordant pairs."""
    b01 = sum((not x) and y for x, y in zip(a_correct, b_correct, strict=True))  # b fixes a
    b10 = sum(x and (not y) for x, y in zip(a_correct, b_correct, strict=True))  # b breaks a
    n = b01 + b10
    if n == 0:
        return {"b_fixes_a": 0, "b_breaks_a": 0, "p_value": 1.0}
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"b_fixes_a": b01, "b_breaks_a": b10, "p_value": p}


def perplexity(total_nll: float, n_tokens: int) -> float:
    return math.exp(total_nll / n_tokens)


def min_detectable_effect(n: int, p: float = 0.5, z: float = 2.8) -> float:
    """Rough minimum accuracy difference detectable with ~80% power at alpha=0.05 for two
    *independent* samples of size n (z = 1.96 + 0.84). Use it to size evaluation sets:
    n=50 at p=0.5 cannot detect differences below ~28 points."""
    return z * math.sqrt(2 * p * (1 - p) / n)

"""Reward-hacking and training-pathology monitors for RLVR.

Each check returns a warning when a statistic crosses a threshold. Warnings are *signals to
inspect samples*, not proof of hacking. Typical patterns covered:

* length_exploitation  : reward correlates with length and lengths grow fast.
* proxy_divergence     : training reward rises while held-out verified accuracy falls.
* answer_collapse      : one final answer dominates across *different* prompts.
* multiple_answers     : several answer markers (tries to game lenient extractors).
* degenerate_repetition: repeated n-grams (loops) in many completions.
* truncation           : many completions hit the token limit (reward silently 0).
* low_signal           : most groups have identical rewards (no learning signal).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def repetition_ratio(text: str, n: int = 4) -> float:
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


@dataclass
class StepRecord:
    reward_mean: float
    length_mean: float
    heldout_acc: float | None


@dataclass
class HackingMonitor:
    window: int = 5
    length_corr_threshold: float = 0.5
    length_growth_threshold: float = 0.5  # +50% over the window
    collapse_threshold: float = 0.5
    multi_answer_threshold: float = 0.05
    repetition_threshold: float = 0.2
    truncation_threshold: float = 0.3
    zero_var_threshold: float = 0.8
    history: list[StepRecord] = field(default_factory=list)

    def update(
        self,
        rewards: list[float],
        lengths: list[int],
        completions: list[str],
        answers: list[str | None],
        prompt_ids: list[int],
        truncated: list[bool],
        flags: list[list[str]],
        frac_zero_var_groups: float,
        heldout_acc: float | None = None,
    ) -> list[str]:
        warnings: list[str] = []
        r = np.asarray(rewards, dtype=float)
        L = np.asarray(lengths, dtype=float)
        self.history.append(StepRecord(float(r.mean()), float(L.mean()), heldout_acc))
        if r.std() > 0 and L.std() > 0:
            corr = float(np.corrcoef(r, L)[0, 1])
            hist = self.history[-self.window :]
            growth = hist[-1].length_mean / max(1e-9, hist[0].length_mean) - 1 if len(hist) > 1 else 0.0
            if corr > self.length_corr_threshold and growth > self.length_growth_threshold:
                warnings.append(f"length_exploitation corr={corr:.2f} growth={growth:.0%}")
        accs = [h for h in self.history[-self.window :] if h.heldout_acc is not None]
        if len(accs) >= 3:
            dr = accs[-1].reward_mean - accs[0].reward_mean
            da = (accs[-1].heldout_acc or 0.0) - (accs[0].heldout_acc or 0.0)
            if dr > 0.05 and da < -0.05:
                warnings.append(f"proxy_divergence train_reward=+{dr:.2f} heldout_acc={da:+.2f}")
        distinct_prompts = len(set(prompt_ids))
        valid = [(a, p) for a, p in zip(answers, prompt_ids, strict=True) if a is not None]
        if distinct_prompts >= 4 and valid:
            top, count = Counter(a for a, _ in valid).most_common(1)[0]
            prompts_with_top = len({p for a, p in valid if a == top})
            if count / len(valid) > self.collapse_threshold and prompts_with_top >= distinct_prompts / 2:
                warnings.append(f"answer_collapse answer={top!r} share={count / len(valid):.0%}")
        multi = np.mean(["multiple_answers" in f for f in flags]) if flags else 0.0
        if multi > self.multi_answer_threshold:
            warnings.append(f"multiple_answers rate={multi:.0%}")
        rep = np.mean([repetition_ratio(c) > 0.5 for c in completions]) if completions else 0.0
        if rep > self.repetition_threshold:
            warnings.append(f"degenerate_repetition rate={rep:.0%}")
        trunc = float(np.mean(truncated)) if truncated else 0.0
        if trunc > self.truncation_threshold:
            warnings.append(f"truncation rate={trunc:.0%}")
        if frac_zero_var_groups > self.zero_var_threshold:
            warnings.append(f"low_signal zero_variance_groups={frac_zero_var_groups:.0%}")
        return warnings

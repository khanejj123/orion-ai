"""Curriculum learning: staged data mixtures and difficulty ordering.

``MixtureSchedule`` defines source weights as a function of training progress
(``step / max_steps``), e.g. web-heavy early, math/code-heavy late (a common "annealing"
recipe). Whether a curriculum helps is an empirical question: always compare against the
constant mixture with the same total token counts per source.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from orion.data.shards import Batch, TokenShardDataset

T = TypeVar("T")


@dataclass
class Stage:
    until: float  # progress in (0, 1]
    weights: dict[str, float]


class MixtureSchedule:
    def __init__(self, stages: Sequence[Stage], interpolate: bool = False) -> None:
        if not stages or abs(stages[-1].until - 1.0) > 1e-9:
            raise ValueError("last stage must end at progress 1.0")
        if any(a.until >= b.until for a, b in zip(stages, stages[1:], strict=False)):
            raise ValueError("stage boundaries must be increasing")
        self.stages = list(stages)
        self.interpolate = interpolate
        self.sources = sorted({s for st in stages for s in st.weights})

    def weights_at(self, progress: float) -> dict[str, float]:
        progress = min(max(progress, 0.0), 1.0)
        prev_until = 0.0
        for i, st in enumerate(self.stages):
            if progress <= st.until:
                w = dict(st.weights)
                if self.interpolate and i + 1 < len(self.stages):
                    # linear blend towards the next stage inside this stage
                    nxt = self.stages[i + 1].weights
                    a = (progress - prev_until) / (st.until - prev_until)
                    w = {s: (1 - a) * st.weights.get(s, 0.0) + a * nxt.get(s, 0.0) for s in self.sources}
                total = sum(w.values())
                return {s: w.get(s, 0.0) / total for s in self.sources}
            prev_until = st.until
        raise AssertionError("unreachable")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MixtureSchedule:
        return cls(
            [Stage(float(s["until"]), dict(s["weights"])) for s in d["stages"]], d.get("interpolate", False)
        )


class MixtureShardDataset:
    """Same ``batch()`` interface as :class:`TokenShardDataset`, sampling each window's source
    from the schedule at the current progress. Deterministic in ``(seed, step, micro, rank)``."""

    def __init__(
        self,
        sources: dict[str, Sequence[str | Path]],
        seq_len: int,
        schedule: MixtureSchedule,
        max_steps: int,
    ) -> None:
        missing = set(schedule.sources) - set(sources)
        if missing:
            raise ValueError(f"schedule references unknown sources {missing}")
        self.datasets = {k: TokenShardDataset(v, seq_len) for k, v in sources.items()}
        self.schedule = schedule
        self.max_steps = max_steps
        self.seq_len = seq_len
        self.n_tokens = sum(d.n_tokens for d in self.datasets.values())
        self.source_counts: dict[str, int] = {k: 0 for k in sources}

    def batch(self, batch_size: int, seed: int, step: int, micro: int = 0, rank: int = 0) -> Batch:
        import torch

        w = self.schedule.weights_at(step / self.max_steps)
        names = list(w)
        probs = np.array([w[n] for n in names])
        rng = np.random.default_rng([seed, step, micro, rank, 7])
        rows = []
        for _ in range(batch_size):
            src = names[int(rng.choice(len(names), p=probs))]
            self.source_counts[src] += 1
            rows.append(self.datasets[src]._window(rng))
        win = torch.from_numpy(np.stack(rows))
        return Batch(win[:, :-1].contiguous(), win[:, 1:].contiguous())


def difficulty_curriculum(
    items: Sequence[T], difficulty: Callable[[T], float], n_stages: int = 3
) -> list[list[T]]:
    """Split items into ``n_stages`` buckets of increasing difficulty (e.g. solution length,
    number of reasoning steps, or the base model's failure rate)."""
    ordered = sorted(items, key=difficulty)
    k = len(ordered)
    return [list(ordered[i * k // n_stages : (i + 1) * k // n_stages]) for i in range(n_stages)]

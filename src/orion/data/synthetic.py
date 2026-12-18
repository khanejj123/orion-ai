"""Deterministic synthetic arithmetic corpus for smoke tests.

The corpus is generated (not downloaded), so CI needs no network access and the
train / validation split is disjoint *by construction* (split on the unique
problem string, not on the token stream).
"""

from __future__ import annotations

import random

import torch


def make_arithmetic_problems(
    n: int, max_operand: int = 99, seed: int = 0, ops: tuple[str, ...] = ("+", "-", "*")
) -> list[str]:
    """Return ``n`` unique lines such as ``"37+45=82"`` or ``"12*7=84"``."""
    rng = random.Random(seed)
    op_list = list(ops)
    seen: set[str] = set()
    limit = len(ops) * (max_operand + 1) ** 2
    if n > limit:
        raise ValueError(f"Cannot draw {n} unique problems (max {limit})")
    while len(seen) < n:
        a, b = rng.randint(0, max_operand), rng.randint(0, max_operand)
        op = rng.choice(op_list)
        res = a + b if op == "+" else a - b if op == "-" else a * b
        seen.add(f"{a}{op}{b}={res}")
    lines = sorted(seen)
    rng.shuffle(lines)
    return lines


def split_problems(lines: list[str], val_fraction: float = 0.1) -> tuple[list[str], list[str]]:
    n_val = max(1, int(len(lines) * val_fraction))
    return lines[n_val:], lines[:n_val]


class TokenStream:
    """Concatenated token stream sampled as random ``(x, y)`` windows (next-token targets)."""

    def __init__(self, ids: list[int], seq_len: int) -> None:
        if len(ids) <= seq_len + 1:
            raise ValueError("Token stream shorter than seq_len + 1")
        self.data = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.data.numel()

    def get_batch(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hi = self.data.numel() - self.seq_len - 1
        starts = torch.randint(0, hi + 1, (batch_size,), generator=generator)
        offs = torch.arange(self.seq_len + 1)
        windows = self.data[starts.unsqueeze(1) + offs]
        return windows[:, :-1], windows[:, 1:]

"""Memory-mapped token shards and deterministic, resumable batch sampling.

Shard format: flat little-endian ``uint16`` (vocab < 65 536) or ``uint32`` token ids in
``<name>.bin``, with a JSON sidecar ``<name>.json`` (dtype, n_tokens, eos_id, sha256).
Documents are separated by ``eos_id``.

Sampling is *stateless*: the windows of global step ``s``, micro-step ``m`` on rank ``r`` are
a pure function of ``(seed, s, m, r)``. Resuming from a checkpoint at step ``s`` therefore
reproduces exactly the batches an uninterrupted run would have seen, with no loader state.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def write_shard(
    path: str | Path, tokens: np.ndarray | list[int], eos_id: int, vocab_size: int
) -> dict[str, Any]:
    path = Path(path)
    dtype = np.uint16 if vocab_size <= 65_536 else np.uint32
    arr = np.asarray(tokens, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(path.with_suffix(".bin"))
    meta = {
        "dtype": np.dtype(dtype).name,
        "n_tokens": int(arr.size),
        "eos_id": eos_id,
        "vocab_size": vocab_size,
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta


@dataclass
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    position_ids: torch.Tensor | None = None
    doc_ids: torch.Tensor | None = None

    def to(self, device: torch.device, non_blocking: bool = True) -> Batch:
        def mv(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            if device.type == "cuda":
                t = t.pin_memory()
            return t.to(device, non_blocking=non_blocking)

        x, y = mv(self.x), mv(self.y)
        assert x is not None and y is not None
        return Batch(x, y, mv(self.position_ids), mv(self.doc_ids))


def doc_ids_and_positions(window: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For a ``(B, T)`` window, document index and in-document position of each token.

    A new document starts *after* every EOS token (the EOS belongs to the preceding doc).
    """
    is_eos = (window == eos_id).long()
    starts = torch.zeros_like(is_eos)
    starts[:, 1:] = is_eos[:, :-1]
    doc = starts.cumsum(dim=1)
    t = window.size(1)
    idx = torch.arange(t).expand_as(window)
    # position = idx - index of the first token of the current doc
    first = torch.where(starts.bool(), idx, torch.zeros_like(idx))
    first[:, 0] = 0
    first = torch.cummax(first, dim=1).values
    return doc, idx - first


class TokenShardDataset:
    """Random fixed-length windows over the concatenation of one or more shards."""

    def __init__(self, paths: Sequence[str | Path], seq_len: int, packing_mask: bool = False) -> None:
        self.seq_len = seq_len
        self.packing_mask = packing_mask
        self.arrays: list[np.memmap] = []
        self.eos_id: int | None = None
        for p in paths:
            p = Path(p)
            meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            arr = np.memmap(p.with_suffix(".bin"), dtype=meta["dtype"], mode="r")
            if arr.size != meta["n_tokens"]:
                raise ValueError(f"{p}: size mismatch with metadata (corrupted shard?)")
            if arr.size <= seq_len + 1:
                continue
            self.arrays.append(arr)
            self.eos_id = meta["eos_id"]
        if not self.arrays:
            raise ValueError("No shard is longer than seq_len + 1")
        sizes = np.array([a.size - seq_len - 1 for a in self.arrays], dtype=np.float64)
        self.weights = sizes / sizes.sum()  # sample shards proportionally to their size
        self.n_tokens = int(sum(a.size for a in self.arrays))

    def _window(self, rng: np.random.Generator) -> np.ndarray:
        a = self.arrays[int(rng.choice(len(self.arrays), p=self.weights))]
        start = int(rng.integers(0, a.size - self.seq_len - 1))
        return np.asarray(a[start : start + self.seq_len + 1], dtype=np.int64)

    def batch(self, batch_size: int, seed: int, step: int, micro: int = 0, rank: int = 0) -> Batch:
        rng = np.random.default_rng([seed, step, micro, rank])
        w = torch.from_numpy(np.stack([self._window(rng) for _ in range(batch_size)]))
        x, y = w[:, :-1].contiguous(), w[:, 1:].contiguous()
        if not self.packing_mask:
            return Batch(x, y)
        assert self.eos_id is not None
        doc, pos = doc_ids_and_positions(x, self.eos_id)
        # Do not train to predict the first token of a new document from the previous one.
        y = y.clone()
        y[(x == self.eos_id)] = -100
        return Batch(x, y, pos, doc)

    def sequential_batches(self, batch_size: int, max_batches: int | None = None):  # type: ignore[no-untyped-def]
        """Deterministic non-overlapping windows (for validation / test perplexity)."""
        n = 0
        buf: list[np.ndarray] = []
        for a in self.arrays:
            for start in range(0, a.size - self.seq_len - 1, self.seq_len):
                buf.append(np.asarray(a[start : start + self.seq_len + 1], dtype=np.int64))
                if len(buf) == batch_size:
                    w = torch.from_numpy(np.stack(buf))
                    buf = []
                    yield Batch(w[:, :-1].contiguous(), w[:, 1:].contiguous())
                    n += 1
                    if max_batches is not None and n >= max_batches:
                        return
        if buf:
            w = torch.from_numpy(np.stack(buf))
            yield Batch(w[:, :-1].contiguous(), w[:, 1:].contiguous())

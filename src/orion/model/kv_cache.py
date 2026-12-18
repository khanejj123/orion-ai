"""Static (pre-allocated) key/value cache for autoregressive decoding."""

from __future__ import annotations

import torch


class KVCache:
    """Per-layer pre-allocated K/V buffers of shape ``(B, n_kv_heads, max_len, head_dim)``.

    Storing only the ``n_kv_heads`` heads (not the expanded query heads) is what
    makes GQA memory-efficient: cache size is divided by ``n_heads / n_kv_heads``.

    The cache tracks a single shared ``pos`` (all sequences in the batch have the
    same length; left-padding/ragged batches are out of scope for V0.1).
    """

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_len: int,
        head_dim: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (batch_size, n_kv_heads, max_len, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layers)]
        self.max_len = max_len
        self.pos = 0

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new ``k, v`` (``(B, Hkv, T, D)``) at ``self.pos`` and return the full prefix.

        ``self.pos`` is NOT advanced here; call :meth:`advance` once per forward pass
        after all layers have been updated.
        """
        t = k.size(2)
        end = self.pos + t
        if end > self.max_len:
            raise ValueError(f"KV cache overflow: {end} > {self.max_len}")
        self.k[layer][:, :, self.pos : end] = k
        self.v[layer][:, :, self.pos : end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def advance(self, n: int) -> None:
        self.pos += n

    def reset(self) -> None:
        self.pos = 0

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

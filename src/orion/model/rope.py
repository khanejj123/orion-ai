"""Rotary Positional Embeddings (Su et al., 2021, "RoFormer") with context-extension scaling."""

from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map ``[x1, x2] -> [-x2, x1]`` on the last dimension (split-half convention)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` ``(B, H, T, D)`` with ``cos``/``sin`` of shape ``(T, D)`` or ``(B, 1, T, D)``."""
    return (x * cos) + (rotate_half(x) * sin)


def rope_inv_freq(
    head_dim: int,
    theta: float,
    scaling: str | None = None,
    factor: float = 1.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    r"""Inverse frequencies :math:`\omega_i` for ``i in [0, D/2)``.

    - ``None``: :math:`\omega_i = \theta^{-2i/D}`.
    - ``"linear"`` (position interpolation): :math:`\omega_i / s`, i.e. positions are
      compressed by ``s`` so that ``s * T_train`` maps into the trained angle range.
    - ``"ntk"`` (NTK-aware): base :math:`\theta' = \theta s^{D/(D-2)}`. High frequencies
      (local order) are almost unchanged, the lowest frequency is divided by exactly ``s``.
    """
    exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
    if scaling == "ntk" and factor != 1.0:
        theta = theta * factor ** (head_dim / (head_dim - 2))
    inv_freq = 1.0 / (theta**exponent)
    if scaling == "linear":
        inv_freq = inv_freq / factor
    return inv_freq


class RotaryEmbedding(nn.Module):
    r"""Precomputes RoPE cos/sin tables.

    A vector at position :math:`m` is rotated by angle :math:`m\,\omega_i` in each 2D plane
    ``(i, i + D/2)`` so that :math:`\langle R_m q, R_n k\rangle` depends only on :math:`m - n`.
    The split-half pairing matches Hugging Face Llama, which makes weight export exact.
    """

    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10_000.0,
        scaling: str | None = None,
        scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even")
        self.head_dim, self.theta = head_dim, theta
        self.scaling, self.scaling_factor = scaling, scaling_factor
        self.max_seq_len = max_seq_len
        cos, sin = self._tables(torch.device("cpu"))
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def _tables(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        # Explicit devices: tables stay real even under a ``torch.device("meta")`` context.
        inv_freq = rope_inv_freq(self.head_dim, self.theta, self.scaling, self.scaling_factor, device)
        t = torch.arange(self.max_seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # (T, D/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, D)
        return emb.cos(), emb.sin()

    @torch.no_grad()
    def reset_tables(self) -> None:
        """Recompute the (non-persistent) tables, e.g. after meta-device initialisation."""
        device = self.cos_cached.device
        if device.type == "meta":
            device = torch.device("cpu")
        self.cos_cached, self.sin_cached = self._tables(device)

    def forward(self, start_pos: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)`` ``(T, D)`` for positions ``[start_pos, start_pos + seq_len)``."""
        end = start_pos + seq_len
        if end > self.max_seq_len:
            raise ValueError(f"Position {end} exceeds max_seq_len={self.max_seq_len}")
        return self.cos_cached[start_pos:end], self.sin_cached[start_pos:end]

    def gather(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample positions ``(B, T)`` -> ``(cos, sin)`` of shape ``(B, 1, T, D)``.

        Used with sequence packing, where positions restart at 0 for every document.
        """
        if int(position_ids.max()) >= self.max_seq_len:
            raise ValueError("position id exceeds max_seq_len")
        return self.cos_cached[position_ids].unsqueeze(1), self.sin_cached[position_ids].unsqueeze(1)

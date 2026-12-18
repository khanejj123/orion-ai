"""SwiGLU feed-forward network (Shazeer, 2020, "GLU Variants Improve Transformer")."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    r""":math:`\mathrm{FFN}(x) = W_2\,(\mathrm{SiLU}(W_1 x) \odot W_3 x)`.

    Three matrices instead of two, so the hidden width is usually reduced to
    ``8/3 * d_model`` to keep the parameter count of a ``4 * d_model`` GELU MLP.
    """

    def __init__(self, d_model: int, hidden: int, bias: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=bias)  # W1
        self.w_up = nn.Linear(d_model, hidden, bias=bias)  # W3
        self.w_down = nn.Linear(hidden, d_model, bias=bias)  # W2
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))

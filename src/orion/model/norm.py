"""Root Mean Square Layer Normalisation (Zhang & Sennrich, 2019)."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    r"""RMSNorm: :math:`y = x / \sqrt{\mathrm{mean}(x^2) + \epsilon} \odot g`.

    Unlike LayerNorm there is no mean-centering and no bias, which saves compute
    and empirically matches LayerNorm quality in LLMs. The statistic is computed
    in float32 for numerical stability under bf16/fp16 autocast.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms_inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms_inv).type_as(x) * self.weight

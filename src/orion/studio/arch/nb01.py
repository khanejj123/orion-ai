"""The from-scratch ORION Transformer exactly as trained in ``ORION_01_Overnight_Kaggle`` (v1.1/v1.2).

Same module names and parameter layout as the notebook (``emb``, ``blocks.N.a.{q,k,v,o}``,
``blocks.N.{n1,n2,g,u,o}``, ``norm``), so ``best.pt['model']``, ``last.pt['model']`` and
``orion_weights.pt`` load with ``strict=True``. RoPE uses the notebook's *interleaved* pairing
(``x[..., ::2], x[..., 1::2]``), which differs from the V2 package (split-half): the V2
``OrionTransformer`` must NOT be used to serve these weights.

Default config (vocab 8192, d 384, 6 layers, 6/2 heads, SwiGLU 1024, ctx 256) has
3,145,728 + 6 x 1,573,632 + 384 = **12,587,904** parameters (``count_params``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NB01Config:
    vocab: int = 8192
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 1024
    context: int = 256

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NB01Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown NB01 config keys: {sorted(unknown)}")
        return cls(**{k: int(v) for k, v in d.items()})

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def count_params(c: NB01Config) -> int:
    """Analytic parameter count (tied embeddings, no biases)."""
    hd = c.dim // c.heads
    attn = c.dim * c.heads * hd + 2 * c.dim * c.kv_heads * hd + c.dim * c.dim
    mlp = 3 * c.dim * c.hidden
    block = attn + mlp + 2 * c.dim
    return c.vocab * c.dim + c.layers * block + c.dim


class RMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def rope(x: torch.Tensor) -> torch.Tensor:
    d = x.size(-1)
    t = x.size(-2)
    freq = 10000 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    a = torch.outer(torch.arange(t, device=x.device, dtype=torch.float32), freq)
    c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    e, o = x[..., ::2], x[..., 1::2]
    return torch.stack((e * c - o * s, e * s + o * c), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, c: NB01Config) -> None:
        super().__init__()
        self.c = c
        self.d = c.dim // c.heads
        if not (c.dim % c.heads == 0 and self.d % 2 == 0 and c.heads % c.kv_heads == 0):
            raise ValueError(f"inconsistent attention config: {c}")
        self.q = nn.Linear(c.dim, c.heads * self.d, bias=False)
        self.k = nn.Linear(c.dim, c.kv_heads * self.d, bias=False)
        self.v = nn.Linear(c.dim, c.kv_heads * self.d, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        c = self.c
        q = rope(self.q(x).view(b, t, c.heads, self.d).transpose(1, 2))
        k = rope(self.k(x).view(b, t, c.kv_heads, self.d).transpose(1, 2))
        v = self.v(x).view(b, t, c.kv_heads, self.d).transpose(1, 2)
        k = k.repeat_interleave(c.heads // c.kv_heads, dim=1)
        v = v.repeat_interleave(c.heads // c.kv_heads, dim=1)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(z.transpose(1, 2).contiguous().view(b, t, c.dim))


class Block(nn.Module):
    def __init__(self, c: NB01Config) -> None:
        super().__init__()
        self.n1 = RMSNorm(c.dim)
        self.n2 = RMSNorm(c.dim)
        self.a = Attention(c)
        self.g = nn.Linear(c.dim, c.hidden, bias=False)
        self.u = nn.Linear(c.dim, c.hidden, bias=False)
        self.o = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.a(self.n1(x))
        y = self.n2(x)
        return x + self.o(F.silu(self.g(y)) * self.u(y))


class OrionNB01(nn.Module):
    def __init__(self, c: NB01Config) -> None:
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm = RMSNorm(c.dim)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if x.shape[1] > self.c.context:
            raise ValueError(f"sequence length {x.shape[1]} > context {self.c.context}")
        z = self.emb(x)
        for block in self.blocks:
            z = block(z)
        logits = F.linear(self.norm(z), self.emb.weight)
        loss = F.cross_entropy(logits.reshape(-1, self.c.vocab), y.reshape(-1)) if y is not None else None
        return logits, loss


def infer_config(state_dict: dict[str, torch.Tensor], heads: int, context: int) -> NB01Config:
    """Recover the config from weight shapes. ``heads`` and ``context`` are not identifiable from
    shapes alone (q is dim x dim; RoPE has no parameters) and must come from the checkpoint/config."""
    vocab, dim = state_dict["emb.weight"].shape
    layers = 1 + max(int(k.split(".")[1]) for k in state_dict if k.startswith("blocks."))
    hidden = state_dict["blocks.0.g.weight"].shape[0]
    kv_rows = state_dict["blocks.0.a.k.weight"].shape[0]
    hd = dim // heads
    if kv_rows % hd:
        raise ValueError(f"k projection rows {kv_rows} not divisible by head_dim {hd}: wrong `heads`?")
    return NB01Config(
        vocab=vocab,
        dim=dim,
        layers=layers,
        heads=heads,
        kv_heads=kv_rows // hd,
        hidden=hidden,
        context=context,
    )


@torch.no_grad()
def sequence_nll(model: OrionNB01, ids: list[int], stride: int | None = None) -> tuple[float, int]:
    """Sum of next-token NLL over ``ids`` with a sliding window (context-limited), and token count.
    ``stride`` defaults to the full context (non-overlapping windows, like the notebook's evaluate())."""
    T = model.c.context
    stride = stride or T
    device = next(model.parameters()).device
    total, count, prev_end = 0.0, 0, 0
    for begin in range(0, max(1, len(ids) - 1), stride):
        end = min(begin + T, len(ids) - 1)
        if end <= begin:
            break
        x = torch.tensor([ids[begin:end]], device=device)
        y = torch.tensor([ids[begin + 1 : end + 1]], device=device)
        logits, _ = model(x)
        nll = F.cross_entropy(logits[0].float(), y[0], reduction="none")
        new = end - max(prev_end, begin)  # score each target once
        total += float(nll[-new:].sum())
        count += new
        prev_end = end
        if end == len(ids) - 1:
            break
    return total, count


def perplexity(nll_sum: float, n: int) -> float:
    return math.exp(nll_sum / n) if n else float("nan")

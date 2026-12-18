"""Verbatim model code from ChatGPT's ORION_01_Overnight_Kaggle.ipynb (cell 9), reformatted
only (no semantic change), used as the *baseline* in ``bench_training.py``.

Source notebook preserved unchanged in ``notebooks/original/``.
"""

# ruff: noqa
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int = 8192
    dim: int = 384
    layers: int = 6
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 1024
    context: int = 256


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def rope(x):
    d = x.size(-1)
    t = x.size(-2)
    freq = 10000 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    a = torch.outer(torch.arange(t, device=x.device, dtype=torch.float32), freq)
    c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    e, o = x[..., ::2], x[..., 1::2]
    return torch.stack((e * c - o * s, e * s + o * c), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.d = c.dim // c.heads
        assert c.dim % c.heads == 0 and self.d % 2 == 0 and c.heads % c.kv_heads == 0
        self.q = nn.Linear(c.dim, c.heads * self.d, bias=False)
        self.k = nn.Linear(c.dim, c.kv_heads * self.d, bias=False)
        self.v = nn.Linear(c.dim, c.kv_heads * self.d, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x):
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
    def __init__(self, c):
        super().__init__()
        self.n1 = RMSNorm(c.dim)
        self.n2 = RMSNorm(c.dim)
        self.a = Attention(c)
        self.g = nn.Linear(c.dim, c.hidden, bias=False)
        self.u = nn.Linear(c.dim, c.hidden, bias=False)
        self.o = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x):
        x = x + self.a(self.n1(x))
        y = self.n2(x)
        return x + self.o(F.silu(self.g(y)) * self.u(y))


class Orion(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm = RMSNorm(c.dim)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, y=None):
        assert x.shape[1] <= self.c.context
        z = self.emb(x)
        for block in self.blocks:
            z = block(z)
        logits = F.linear(self.norm(z), self.emb.weight)
        loss = F.cross_entropy(logits.reshape(-1, self.c.vocab), y.reshape(-1)) if y is not None else None
        return logits, loss

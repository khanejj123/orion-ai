"""Causal Grouped-Query Attention with RoPE, optional QK-norm, KV cache and document masking."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from orion.model.config import OrionConfig
from orion.model.kv_cache import KVCache
from orion.model.norm import RMSNorm
from orion.model.rope import apply_rope

_SDPA_HAS_GQA = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand ``(B, Hkv, T, D)`` to ``(B, Hkv * n_rep, T, D)``.

    Query head ``h`` attends to KV head ``h // n_rep`` (contiguous grouping).
    """
    if n_rep == 1:
        return x
    return x.repeat_interleave(n_rep, dim=1)


def causal_mask(q_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    """Boolean mask ``(q_len, kv_len)``; ``True`` = may attend.

    Queries are the last ``q_len`` positions of a ``kv_len`` sequence, so query
    ``i`` (absolute position ``kv_len - q_len + i``) may see keys ``j <= kv_len - q_len + i``.
    """
    offset = kv_len - q_len
    q_idx = torch.arange(q_len, device=device).unsqueeze(1)
    k_idx = torch.arange(kv_len, device=device).unsqueeze(0)
    return k_idx <= q_idx + offset


def document_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Block-diagonal causal mask ``(B, 1, T, T)`` for packed sequences.

    Token ``i`` may attend to ``j`` iff ``j <= i`` and both belong to the same document,
    so packed documents never see each other (no cross-document contamination).
    """
    t = doc_ids.size(1)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    causal = torch.ones(t, t, dtype=torch.bool, device=doc_ids.device).tril()
    return (same_doc & causal).unsqueeze(1)


def reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    r"""Explicit :math:`\mathrm{softmax}(QK^\top/\sqrt{d} + M)V`, used as a test oracle."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores.float(), dim=-1).type_as(q) @ v


class GroupedQueryAttention(nn.Module):
    """Multi-head causal self-attention with ``n_kv_heads <= n_heads`` (GQA).

    Shapes: input ``(B, T, d_model)``; Q is ``(B, H, T, D)``; K, V are ``(B, Hkv, T, D)``.
    :func:`torch.nn.functional.scaled_dot_product_attention` dispatches to FlashAttention-2
    (sm80+, fp16/bf16, no explicit mask), memory-efficient attention, or the math kernel.
    """

    def __init__(self, cfg: OrionConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_rep
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.native_gqa = cfg.gqa_impl == "native" and _SDPA_HAS_GQA
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=cfg.bias)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=cfg.bias)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=cfg.bias)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=cfg.bias)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``attn_mask`` (bool, ``True`` = attend) overrides the default causal mask."""
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        kv_len = k.size(2)
        dropout_p = self.dropout if self.training else 0.0
        kwargs: dict[str, Any] = {}
        if self.native_gqa and self.n_rep > 1:
            kwargs["enable_gqa"] = True
        else:
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)
        elif kv_len == t:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True, **kwargs)
        else:
            # Past context from the cache: rectangular causal mask with an offset.
            # (is_causal=True in SDPA aligns to the top-left, which is wrong here.)
            mask = causal_mask(t, kv_len, x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, **kwargs)

        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.resid_dropout(self.wo(out))

"""ORION decoder-only Transformer (pre-norm, RoPE, GQA, SwiGLU/MoE, RMSNorm)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from orion.model.attention import GroupedQueryAttention, document_causal_mask
from orion.model.config import OrionConfig
from orion.model.kv_cache import KVCache
from orion.model.mlp import SwiGLU
from orion.model.moe import MoEFeedForward
from orion.model.norm import RMSNorm
from orion.model.rope import RotaryEmbedding


@dataclass
class ForwardAux:
    """Side outputs of the last forward pass.

    Stored as detached tensors (no host-device sync in the hot loop); call ``float()``
    only when logging.
    """

    ce_loss: torch.Tensor | None = None
    moe_aux_loss: torch.Tensor | None = None
    moe_z_loss: torch.Tensor | None = None


class DecoderBlock(nn.Module):
    """Pre-norm residual block: ``x + Attn(Norm(x))`` then ``h + FFN(Norm(h))``.

    ``forward`` returns ``(y, moe_lb_loss, moe_z_loss)``; the losses are 0 for dense blocks.
    """

    def __init__(self, cfg: OrionConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        assert cfg.ffn_hidden is not None and cfg.moe_ffn_hidden is not None
        self.ffn: SwiGLU | MoEFeedForward
        if cfg.is_moe_layer(layer_idx):
            self.ffn = MoEFeedForward(
                cfg.d_model,
                cfg.moe_ffn_hidden,
                cfg.n_experts,
                cfg.n_experts_per_token,
                cfg.n_shared_experts,
                cfg.bias,
                cfg.dropout,
            )
        else:
            self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden, cfg.bias, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = x + self.attn(self.attn_norm(x), cos, sin, kv_cache, attn_mask)
        if isinstance(self.ffn, MoEFeedForward):
            y, lb, z = self.ffn(self.ffn_norm(h))
            return h + y, lb, z
        zero = h.new_zeros((), dtype=torch.float32)
        return h + self.ffn(self.ffn_norm(h)), zero, zero


class OrionTransformer(nn.Module):
    """Decoder-only language model (dense or MoE).

    ``forward(idx, targets)`` returns ``(logits, loss)``. With targets the loss is the mean
    next-token cross-entropy (``ignore_index`` skipped) **plus** the weighted MoE auxiliary
    losses for sparse models. The individual terms are stored in ``self.last_aux``.

    Sequence packing: pass ``doc_ids`` ``(B, T)`` to forbid attention across documents and
    ``position_ids`` ``(B, T)`` to restart RoPE positions inside each document.
    """

    def __init__(self, cfg: OrionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([DecoderBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(
            cfg.head_dim, cfg.max_seq_len, cfg.rope_theta, cfg.rope_scaling, cfg.rope_scaling_factor
        )
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.last_aux = ForwardAux()
        self.apply(self._init_weights)
        # GPT-2 style scaled init of residual output projections: keeps the
        # variance of the residual stream ~constant with depth.
        resid_std = cfg.init_std / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("attn.wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        """Count unique parameters (tied weights counted once)."""
        n = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            n -= self.tok_emb.weight.numel()
        return n

    def new_kv_cache(
        self, batch_size: int, max_len: int | None = None, dtype: torch.dtype | None = None
    ) -> KVCache:
        p = next(self.parameters())
        return KVCache(
            n_layers=self.cfg.n_layers,
            batch_size=batch_size,
            n_kv_heads=self.cfg.n_kv_heads,
            max_len=max_len or self.cfg.max_seq_len,
            head_dim=self.cfg.head_dim,
            device=p.device,
            dtype=dtype or p.dtype,
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        ignore_index: int = -100,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, t = idx.shape
        if position_ids is not None:
            if kv_cache is not None:
                raise ValueError("position_ids with a KV cache is not supported")
            cos, sin = self.rope.gather(position_ids)
        else:
            start = kv_cache.pos if kv_cache is not None else 0
            cos, sin = self.rope(start, t)
        attn_mask = document_causal_mask(doc_ids) if doc_ids is not None else None

        x = self.drop(self.tok_emb(idx))
        lb_total = x.new_zeros((), dtype=torch.float32)
        z_total = x.new_zeros((), dtype=torch.float32)
        use_ckpt = self.cfg.gradient_checkpointing and self.training and kv_cache is None
        for block in self.blocks:
            if use_ckpt:
                x, lb, z = checkpoint(block, x, cos, sin, None, attn_mask, use_reentrant=False)
            else:
                x, lb, z = block(x, cos, sin, kv_cache, attn_mask)
            lb_total = lb_total + lb
            z_total = z_total + z
        if kv_cache is not None:
            kv_cache.advance(t)
        logits = self.lm_head(self.final_norm(x))

        loss = None
        self.last_aux = ForwardAux(moe_aux_loss=lb_total.detach(), moe_z_loss=z_total.detach())
        if targets is not None:
            ce = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
            self.last_aux.ce_loss = ce.detach()
            loss = ce
            if self.cfg.is_moe:
                loss = loss + self.cfg.moe_aux_loss_coef * lb_total + self.cfg.moe_z_loss_coef * z_total
        return logits, loss

    def flops_per_token(self, seq_len: int | None = None) -> int:
        """Approximate training FLOPs per token: ``6 N_active + 12 L d T`` (Kaplan / PaLM)."""
        from orion.model.params import count_parameters

        t = seq_len or self.cfg.max_seq_len
        counts = count_parameters(self.cfg)
        # Embedding lookup is not a matmul; the (tied or untied) LM head is.
        n = counts.active - counts.embedding - counts.lm_head + self.cfg.vocab_size * self.cfg.d_model
        return 6 * n + 12 * self.cfg.n_layers * self.cfg.d_model * t

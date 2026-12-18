"""Exact analytic parameter counts for ORION configurations (dense and MoE).

Notation: V vocab, d model width, L layers, H query heads, H_kv KV heads, D head dim,
f dense FFN width, f_e expert width, E routed experts, k active experts, S shared experts.

Per layer:
    attention       = d*H*D (Q) + 2*d*H_kv*D (K,V) + H*D*d (O)  [+ 2*D if qk_norm]
    norms           = 2*d
    dense FFN       = 3*d*f
    MoE FFN (total) = d*E (router) + (E + S) * 3*d*f_e
    MoE FFN (active)= d*E + (k + S) * 3*d*f_e
Model: V*d (embedding) + [V*d if untied head] + sum(layers) + d (final norm).
Biases (``bias=True``) are included when enabled.
"""

from __future__ import annotations

from dataclasses import dataclass

from orion.model.config import OrionConfig


@dataclass(frozen=True)
class ParamCounts:
    total: int
    active: int  # parameters used per token (== total for dense models)
    embedding: int
    attention: int
    ffn_total: int
    ffn_active: int
    norms: int
    lm_head: int  # 0 when tied

    def as_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


def _linear(i: int, o: int, bias: bool) -> int:
    return i * o + (o if bias else 0)


def count_parameters(cfg: OrionConfig) -> ParamCounts:
    d, D, b = cfg.d_model, cfg.head_dim, cfg.bias
    assert cfg.ffn_hidden is not None and cfg.moe_ffn_hidden is not None
    attn = (
        _linear(d, cfg.n_heads * D, b)
        + 2 * _linear(d, cfg.n_kv_heads * D, b)
        + _linear(cfg.n_heads * D, d, b)
        + (2 * D if cfg.qk_norm else 0)
    )

    def swiglu(f: int) -> int:
        return 2 * _linear(d, f, b) + _linear(f, d, b)

    attention = cfg.n_layers * attn
    norms = cfg.n_layers * 2 * d + d
    ffn_total = ffn_active = 0
    for layer in range(cfg.n_layers):
        if cfg.is_moe_layer(layer):
            router = d * cfg.n_experts
            expert = swiglu(cfg.moe_ffn_hidden)
            ffn_total += router + (cfg.n_experts + cfg.n_shared_experts) * expert
            ffn_active += router + (cfg.n_experts_per_token + cfg.n_shared_experts) * expert
        else:
            ffn_total += swiglu(cfg.ffn_hidden)
            ffn_active += swiglu(cfg.ffn_hidden)
    embedding = cfg.vocab_size * d
    lm_head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    base = embedding + lm_head + attention + norms
    return ParamCounts(
        total=base + ffn_total,
        active=base + ffn_active,
        embedding=embedding,
        attention=attention,
        ffn_total=ffn_total,
        ffn_active=ffn_active,
        norms=norms,
        lm_head=lm_head,
    )

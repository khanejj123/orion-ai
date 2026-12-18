"""Model configuration for the ORION decoder-only Transformer (V0.1 + V2 extensions)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

_ROPE_SCALING = (None, "linear", "ntk")
_GQA_IMPL = ("repeat", "native")


@dataclass
class OrionConfig:
    """Hyper-parameters of an ORION decoder-only Transformer.

    Dense core (V0.1):
        vocab_size, max_seq_len, d_model, n_layers, n_heads, n_kv_heads, ffn_hidden,
        ffn_multiple_of, rope_theta, norm_eps, dropout, tie_embeddings, bias, init_std.

    V2 extensions (all default to the V0.1 behaviour):
        rope_scaling: ``None``, ``"linear"`` (position interpolation, Chen et al. 2023) or
            ``"ntk"`` (NTK-aware base rescaling). Used to run beyond the training context.
        rope_scaling_factor: Context extension factor ``s`` (1.0 = no scaling).
        gqa_impl: ``"repeat"`` expands K/V heads before SDPA (works with every kernel);
            ``"native"`` passes ``enable_gqa=True`` to SDPA (PyTorch >= 2.5, avoids the copy).
        qk_norm: Apply RMSNorm to per-head queries and keys (stabilises large-LR training).
        n_experts: 0 for a dense model; > 0 replaces the FFN of MoE layers by
            ``n_experts`` SwiGLU experts with top-``n_experts_per_token`` routing.
        n_experts_per_token: k in top-k routing.
        n_shared_experts: Always-active experts added to routed ones (DeepSeekMoE style).
        moe_ffn_hidden: Hidden width of each expert (defaults to ``ffn_hidden``).
        moe_layer_interval: Every ``moe_layer_interval``-th layer is MoE (1 = all layers).
        moe_aux_loss_coef: Weight of the Switch load-balancing loss.
        moe_z_loss_coef: Weight of the router z-loss (ST-MoE).
        gradient_checkpointing: Recompute block activations in backward to save memory.
    """

    vocab_size: int = 260
    max_seq_len: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_hidden: int | None = None
    ffn_multiple_of: int = 32
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    bias: bool = False
    init_std: float = 0.02
    # --- V2 ---
    rope_scaling: str | None = None
    rope_scaling_factor: float = 1.0
    gqa_impl: str = "repeat"
    qk_norm: bool = False
    n_experts: int = 0
    n_experts_per_token: int = 2
    n_shared_experts: int = 0
    moe_ffn_hidden: int | None = None
    moe_layer_interval: int = 1
    moe_aux_loss_coef: float = 0.01
    moe_z_loss_coef: float = 0.001
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads={self.n_heads} must be divisible by n_kv_heads={self.n_kv_heads}")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim={self.head_dim} must be even for RoPE")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_scaling not in _ROPE_SCALING:
            raise ValueError(f"rope_scaling must be one of {_ROPE_SCALING}")
        if self.rope_scaling_factor < 1.0:
            raise ValueError("rope_scaling_factor must be >= 1")
        if self.gqa_impl not in _GQA_IMPL:
            raise ValueError(f"gqa_impl must be one of {_GQA_IMPL}")
        if self.n_experts < 0 or self.n_shared_experts < 0:
            raise ValueError("expert counts must be non-negative")
        if self.n_experts > 0 and not 1 <= self.n_experts_per_token <= self.n_experts:
            raise ValueError("need 1 <= n_experts_per_token <= n_experts")
        if self.moe_layer_interval < 1:
            raise ValueError("moe_layer_interval must be >= 1")
        if self.ffn_hidden is None:
            hidden = int(8 * self.d_model / 3)
            m = self.ffn_multiple_of
            self.ffn_hidden = m * ((hidden + m - 1) // m)
        if self.moe_ffn_hidden is None:
            self.moe_ffn_hidden = self.ffn_hidden

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_rep(self) -> int:
        """How many query heads share one key/value head."""
        return self.n_heads // self.n_kv_heads

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0

    def is_moe_layer(self, layer_idx: int) -> bool:
        """MoE layers are the ones with ``(layer_idx + 1) % moe_layer_interval == 0``."""
        return self.is_moe and (layer_idx + 1) % self.moe_layer_interval == 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrionConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> OrionConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw.get("model", raw))

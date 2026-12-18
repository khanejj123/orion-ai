"""Neural architecture: decoder-only Transformer (dense and MoE) and its components."""

from orion.model.attention import GroupedQueryAttention, causal_mask, document_causal_mask, repeat_kv
from orion.model.config import OrionConfig
from orion.model.kv_cache import KVCache
from orion.model.mlp import SwiGLU
from orion.model.moe import MoEFeedForward, RouterStats, expert_load_cv
from orion.model.norm import RMSNorm
from orion.model.params import ParamCounts, count_parameters
from orion.model.rope import RotaryEmbedding, apply_rope, rope_inv_freq
from orion.model.transformer import DecoderBlock, OrionTransformer

__all__ = [
    "DecoderBlock",
    "GroupedQueryAttention",
    "KVCache",
    "MoEFeedForward",
    "OrionConfig",
    "OrionTransformer",
    "ParamCounts",
    "RMSNorm",
    "RotaryEmbedding",
    "RouterStats",
    "SwiGLU",
    "apply_rope",
    "causal_mask",
    "count_parameters",
    "document_causal_mask",
    "expert_load_cv",
    "repeat_kv",
    "rope_inv_freq",
]

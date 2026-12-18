"""Hugging Face wrappers for ORION.

Two integration paths:

1. ``OrionForCausalLM``: a ``PreTrainedModel`` wrapping :class:`OrionTransformer` (dense or
   MoE). Supports ``save_pretrained`` / ``from_pretrained`` (safetensors), ``generate`` and
   the Auto classes after :func:`register_auto_classes`. Generation recomputes the full
   prefix at each step (no HF cache integration yet) — correct but slow; use
   :func:`orion.inference.generate` for fast local decoding.
2. :func:`export_to_llama`: converts a *dense* ORION model to ``LlamaForCausalLM`` with
   identical logits. ORION uses the same split-half RoPE convention, RMSNorm, SwiGLU and GQA
   as Llama, so the mapping is a pure renaming. The exported model works with every tool
   that supports Llama (vLLM, llama.cpp conversion, TRL, PEFT).
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationMixin,
    LlamaConfig,
    LlamaForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from orion.model.config import OrionConfig
from orion.model.rope import RotaryEmbedding
from orion.model.transformer import OrionTransformer


class OrionHFConfig(PretrainedConfig):  # type: ignore[no-untyped-call]
    model_type = "orion"

    def __init__(self, orion: dict[str, Any] | None = None, **kwargs: Any) -> None:
        self.orion = OrionConfig.from_dict(orion or {}).to_dict()
        cfg = OrionConfig.from_dict(self.orion)
        kwargs.setdefault("tie_word_embeddings", cfg.tie_embeddings)
        super().__init__(**kwargs)
        self.vocab_size = cfg.vocab_size
        self.hidden_size = cfg.d_model
        self.num_hidden_layers = cfg.n_layers
        self.num_attention_heads = cfg.n_heads
        self.max_position_embeddings = cfg.max_seq_len

    def to_orion(self) -> OrionConfig:
        return OrionConfig.from_dict(dict(self.orion))


class OrionForCausalLM(PreTrainedModel, GenerationMixin):  # type: ignore[no-untyped-call]
    config_class = OrionHFConfig
    base_model_prefix = "orion"
    _no_split_modules = ["DecoderBlock"]
    _supports_sdpa = True
    # transformers>=5 format: {target: source}; applied only when tie_word_embeddings=True.
    _tied_weights_keys = {"orion.lm_head.weight": "orion.tok_emb.weight"}

    def __init__(self, config: OrionHFConfig) -> None:
        super().__init__(config)
        self.orion = OrionTransformer(config.to_orion())
        self.post_init()  # type: ignore[no-untyped-call]

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.orion.tok_emb

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.orion.lm_head

    def _init_weights(self, module: torch.nn.Module) -> None:
        # Parameters are initialised by OrionTransformer itself (or loaded). Only the RoPE
        # tables, which are non-persistent buffers and therefore absent from checkpoints,
        # must be rebuilt when HF materialises the model from the meta device.
        if isinstance(module, RotaryEmbedding):
            module.reset_tables()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        if attention_mask is not None and not bool(attention_mask.all()):
            raise NotImplementedError("Padded batches are not supported by OrionForCausalLM yet")
        logits, _ = self.orion(input_ids)
        loss = None
        if labels is not None:
            # HF convention: labels are aligned with inputs and shifted inside the model.
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids}

    @classmethod
    def from_orion(cls, model: OrionTransformer) -> OrionForCausalLM:
        hf = cls(OrionHFConfig(orion=model.cfg.to_dict()))
        hf.orion.load_state_dict(model.state_dict())
        return hf


def register_auto_classes() -> None:
    """Make ``AutoConfig`` / ``AutoModelForCausalLM`` resolve ``model_type='orion'``."""
    try:
        AutoConfig.register("orion", OrionHFConfig)
        AutoModelForCausalLM.register(OrionHFConfig, OrionForCausalLM)
    except ValueError:
        pass  # already registered


def export_to_llama(model: OrionTransformer) -> LlamaForCausalLM:
    """Convert a dense ORION model to an equivalent ``LlamaForCausalLM``."""
    cfg = model.cfg
    if cfg.is_moe:
        raise ValueError("MoE models cannot be exported to Llama (use OrionForCausalLM)")
    if cfg.qk_norm or cfg.bias:
        raise ValueError("Llama has no QK-norm / linear biases; export would not be exact")
    if cfg.rope_scaling == "ntk":
        # HF "dynamic" NTK rescales only past max_position_embeddings; ours is static.
        raise ValueError("Static NTK scaling has no exact HF Llama equivalent; export refused")
    rope: dict[str, Any] = {"rope_type": "default", "rope_theta": cfg.rope_theta}
    if cfg.rope_scaling == "linear":
        rope = {"rope_type": "linear", "rope_theta": cfg.rope_theta, "factor": cfg.rope_scaling_factor}
    kwargs: dict[str, Any] = dict(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=int(cfg.ffn_hidden or 0),
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        head_dim=cfg.head_dim,
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=cfg.norm_eps,
        tie_word_embeddings=cfg.tie_embeddings,
        attention_bias=False,
        mlp_bias=False,
    )
    if "rope_parameters" in inspect.signature(LlamaConfig.__init__).parameters:  # transformers >= 5
        kwargs["rope_parameters"] = rope
    else:  # transformers 4.x
        kwargs["rope_theta"] = cfg.rope_theta
        kwargs["rope_scaling"] = (
            None if rope["rope_type"] == "default" else {"rope_type": "linear", "factor": rope["factor"]}
        )
    lcfg = LlamaConfig(**kwargs)
    sd = model.state_dict()
    out: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": sd["tok_emb.weight"],
        "model.norm.weight": sd["final_norm.weight"],
        "lm_head.weight": sd["lm_head.weight"],
    }
    names = {
        "attn.wq": "self_attn.q_proj",
        "attn.wk": "self_attn.k_proj",
        "attn.wv": "self_attn.v_proj",
        "attn.wo": "self_attn.o_proj",
        "ffn.w_gate": "mlp.gate_proj",
        "ffn.w_up": "mlp.up_proj",
        "ffn.w_down": "mlp.down_proj",
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm",
    }
    for i in range(cfg.n_layers):
        for src, dst in names.items():
            out[f"model.layers.{i}.{dst}.weight"] = sd[f"blocks.{i}.{src}.weight"]
    llama = LlamaForCausalLM(lcfg)
    missing, unexpected = llama.load_state_dict(out, strict=False)
    missing = [m for m in missing if not (cfg.tie_embeddings and m == "lm_head.weight")]
    if missing or unexpected:
        raise RuntimeError(f"Export mismatch: missing={missing} unexpected={unexpected}")
    llama.eval()  # type: ignore[no-untyped-call]
    return llama

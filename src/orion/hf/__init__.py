"""Hugging Face Transformers integration (optional dependency: ``pip install orion-ai[hf]``)."""

from orion.hf.modeling_orion import (
    OrionForCausalLM,
    OrionHFConfig,
    export_to_llama,
    register_auto_classes,
)

__all__ = ["OrionForCausalLM", "OrionHFConfig", "export_to_llama", "register_auto_classes"]

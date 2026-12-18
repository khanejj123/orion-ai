"""Hugging Face Hub models declared in ``studio.yaml`` and served locally by the ``hf_local`` backend.

A declared model has no measured metric of its own (metrics come from result files, e.g. the QLoRA
comparison). Weights are downloaded on first use into the Hugging Face cache (``HF_HOME``).
"""

from __future__ import annotations

from typing import Any

from orion.studio.registry.ingest.base import IngestContext, IngestResult, register
from orion.studio.schemas import ModelRecord


def hf_cached(repo_id: str, cache_dir: str | None = None) -> bool:
    """True when the model's config is already in the local Hugging Face cache (no network call)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(repo_id, "config.json", cache_dir=cache_dir)
        return isinstance(p, str)
    except Exception:
        return False


@register("hf_model")
def ingest_hf_model(spec: dict[str, Any], ctx: IngestContext) -> IngestResult:
    res = IngestResult()
    repo = spec["hf_model"]
    cached = hf_cached(repo, spec.get("cache_dir"))
    rec = ModelRecord(
        id=spec["id"],
        name=spec.get("name", repo),
        family=spec.get("family", "Hugging Face"),
        backend="hf_local",
        status="available",
        description=spec.get("description", ""),
        base_model=repo,
        architecture={"type": spec.get("arch", "Hugging Face causal LM"), "hf_model": repo},
        tags=["huggingface", "local", *spec.get("tags", [])],
        serving={
            "hf_model": repo,
            "revision": spec.get("revision"),
            "chat": bool(spec.get("chat", True)),
            "system_prompt": spec.get("system_prompt"),
            "approx_download_gb": spec.get("approx_download_gb"),
            "cached": cached,
        },
    )
    rec.notes.append(
        "Weights present in the local Hugging Face cache."
        if cached
        else f"Downloaded from the Hugging Face Hub on first use (~{spec.get('approx_download_gb', '?')} GB, "
        "free) into HF_HOME."
    )
    res.models.append(rec)
    return res

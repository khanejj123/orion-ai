"""Local Hugging Face backend: a causal LM from the Hub, optionally with a LoRA adapter (PEFT).

Serves the QLoRA base (Qwen2.5-0.5B-Instruct) and the ORION QLoRA adapter. Weights are downloaded on
first use into the Hugging Face cache (``HF_HOME``); the backend refuses models whose download would
exceed ``hf_max_download_gb`` (default 4 GB) so that a 100B+ model can never be pulled by mistake.
Generation is free and local (CPU unless a CUDA build of PyTorch is installed).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import torch

from orion.studio.backends.base import (
    BackendError,
    GenerationRequest,
    GenerationResult,
    NotServable,
    generate_from_stream,
    register_backend,
)
from orion.studio.schemas import ModelRecord


def _download_gb(repo: str, revision: str | None) -> float | None:
    """Size of the weight files of ``repo`` from the Hub metadata (None if offline / unknown)."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        total = sum(
            (s.size or 0)
            for s in info.siblings or []
            if s.rfilename.endswith((".safetensors", ".bin")) and "/" not in s.rfilename
        )
        return total / 1e9
    except Exception:
        return None


class HFLocalBackend:
    name = "hf_local"

    def __init__(self, record: ModelRecord, settings: dict[str, Any]) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sv = record.serving
        repo = sv.get("hf_model")
        if not repo:
            raise NotServable(f"{record.id}: no hf_model declared")
        self.model_id = record.id
        self.repo = str(repo)
        self.adapter = sv.get("adapter")
        self.default_system = sv.get("system_prompt")
        self.chat = bool(sv.get("chat", True))
        self.max_cap = int(settings.get("hf_max_new_tokens_cap", settings.get("max_new_tokens_cap", 1024)))
        cache_dir = settings.get("hf_cache_dir") or None
        limit = float(settings.get("hf_max_download_gb", 4.0))
        if not sv.get("cached"):
            gb = _download_gb(self.repo, sv.get("revision"))
            if gb is not None and gb > limit:
                raise NotServable(
                    f"{self.repo} weighs {gb:.1f} GB "
                    f"(> hf_max_download_gb = {limit} GB): refusing to download"
                )
        dev = settings.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        t0 = time.perf_counter()
        try:
            self.tok = AutoTokenizer.from_pretrained(self.adapter or self.repo, cache_dir=cache_dir)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(
                self.repo, cache_dir=cache_dir, revision=sv.get("revision")
            )
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            self.repo, cache_dir=cache_dir, revision=sv.get("revision"), torch_dtype=dtype
        )
        if self.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.load_s = time.perf_counter() - t0
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "hf_model": self.repo,
            "adapter": self.adapter,
            "device": str(self.device),
            "dtype": str(next(self.model.parameters()).dtype),
            "parameters_loaded": self.n_params,
            "load_seconds": round(self.load_s, 2),
            "cost": "free (local)",
        }

    def _input_ids(self, req: GenerationRequest) -> torch.Tensor:
        if self.chat and not req.raw and getattr(self.tok, "chat_template", None):
            msgs = list(req.messages or [{"role": "user", "content": req.prompt or ""}])
            if self.default_system and not any(m.get("role") == "system" for m in msgs):
                msgs = [{"role": "system", "content": self.default_system}, *msgs]
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            if not isinstance(ids, torch.Tensor):  # newer tokenizers may return a BatchEncoding
                ids = ids["input_ids"]
        else:
            text = req.prompt or "\n".join(m["content"] for m in (req.messages or []))
            ids = self.tok(text, return_tensors="pt")["input_ids"]
        return ids.to(self.device)

    def stream(self, req: GenerationRequest) -> Iterator[dict[str, Any]]:
        from transformers import TextIteratorStreamer

        ids = self._input_ids(req)
        n_new = min(int(req.max_new_tokens), self.max_cap)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        kwargs: dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "max_new_tokens": n_new,
            "streamer": streamer,
            "pad_token_id": self.tok.pad_token_id
            if self.tok.pad_token_id is not None
            else self.tok.eos_token_id,
        }
        if req.temperature and req.temperature > 0:
            kwargs.update(do_sample=True, temperature=float(req.temperature))
            if req.top_k:
                kwargs["top_k"] = int(req.top_k)
            if req.top_p:
                kwargs["top_p"] = float(req.top_p)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        result: dict[str, Any] = {}

        def run() -> None:
            try:
                with torch.no_grad():
                    if req.seed is not None:
                        torch.manual_seed(int(req.seed))
                    result["out"] = self.model.generate(**kwargs)
            except Exception as e:  # surfaced after the stream ends
                result["error"] = e
                streamer.end()

        with self._lock:
            th = threading.Thread(target=run, daemon=True)
            th.start()
            for piece in streamer:
                if piece:
                    yield {"type": "delta", "text": piece}
            th.join()
        if "error" in result:
            raise BackendError(f"generation failed: {type(result['error']).__name__}: {result['error']}")
        new = result["out"][0, ids.shape[1] :].tolist()
        eos = self.tok.eos_token_id
        eos_ids = set(eos) if isinstance(eos, list) else {eos}
        stop = "eos" if new and new[-1] in eos_ids else "length"
        yield {
            "type": "done",
            "tokens": len(new),
            "stop_reason": stop,
            "prompt_tokens": int(ids.shape[1]),
            "meta": {"device": str(self.device), "hf_model": self.repo, "adapter": self.adapter},
        }

    def generate(self, req: GenerationRequest) -> GenerationResult:
        return generate_from_stream(self, req, self.model_id)


@register_backend("hf_local")
def _factory(record: ModelRecord, settings: dict[str, Any]) -> HFLocalBackend:
    return HFLocalBackend(record, settings)

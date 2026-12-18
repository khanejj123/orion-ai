"""Local PyTorch backend for the from-scratch ORION_01 Transformer (CPU or GPU, no network, free)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch

from orion.studio.arch.nb01 import NB01Config, OrionNB01, infer_config, perplexity, sequence_nll
from orion.studio.backends.base import (
    BackendError,
    GenerationRequest,
    GenerationResult,
    NotServable,
    generate_from_stream,
    register_backend,
)
from orion.studio.schemas import ModelRecord

REPLACEMENT_CHAR = "\ufffd"  # a partial UTF-8 sequence decodes to U+FFFD: wait for the next token


class ScratchTorchBackend:
    name = "scratch_torch"

    def __init__(self, record: ModelRecord, settings: dict[str, Any]) -> None:
        from tokenizers import Tokenizer

        sv = record.serving
        if not sv.get("weights") or not sv.get("tokenizer"):
            raise NotServable(f"{record.id}: weights or tokenizer missing")
        self.model_id = record.id
        self.max_cap = int(settings.get("max_new_tokens_cap", 1024))
        dev = settings.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        obj = torch.load(sv["weights"], map_location="cpu", weights_only=True)
        sd = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
        cfg_obj = obj if isinstance(obj, dict) and "config" in obj else None
        if cfg_obj is None and sv.get("config_checkpoint") and sv["config_checkpoint"] != sv["weights"]:
            cfg_obj = torch.load(sv["config_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
        if cfg_obj is not None and isinstance(cfg_obj.get("config"), dict):
            self.cfg = NB01Config.from_dict(cfg_obj["config"])
        else:
            self.cfg = infer_config(sd, heads=int(sv.get("heads", 6)), context=int(sv.get("context", 256)))
        self.model = OrionNB01(self.cfg)
        self.model.load_state_dict(sd, strict=True)  # strict: refuse silently mismatched weights
        self.model.to(self.device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.tok = Tokenizer.from_file(str(Path(sv["tokenizer"])))
        if self.tok.get_vocab_size() != self.cfg.vocab:
            raise BackendError(f"tokenizer vocab {self.tok.get_vocab_size()} != model vocab {self.cfg.vocab}")
        eos, bos = self.tok.token_to_id("[EOS]"), self.tok.token_to_id("[BOS]")
        if eos is None or bos is None:
            raise BackendError("tokenizer has no [EOS]/[BOS] token: not the ORION_01 tokenizer")
        self.eos: int = eos
        self.bos: int = bos
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "device": str(self.device),
            "config": self.cfg.to_dict(),
            "parameters_loaded": self.n_params,
            "cost": "free (local)",
        }

    def _prompt_ids(self, req: GenerationRequest) -> list[int]:
        if req.messages:  # not a chat model: concatenate user turns as plain text continuation
            text = "\n".join(m["content"] for m in req.messages if m.get("role") != "system")
        else:
            text = req.prompt or ""
        ids = self.tok.encode(text).ids
        return ids or [self.bos]

    def _next_token(self, ids: list[int], req: GenerationRequest, gen: torch.Generator) -> int:
        x = torch.tensor([ids[-self.cfg.context :]], device=self.device)
        logits = self.model(x)[0][0, -1].float().cpu()
        if req.temperature <= 0:
            return int(logits.argmax())
        logits = logits / req.temperature
        if req.top_k:
            kth = torch.topk(logits, min(req.top_k, logits.numel())).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = logits.softmax(-1)
        if req.top_p and req.top_p < 1.0:
            sp, si = probs.sort(descending=True)
            keep = sp.cumsum(-1) - sp < req.top_p
            probs = torch.zeros_like(probs).scatter(0, si[keep], sp[keep])
            probs = probs / probs.sum()
        return int(torch.multinomial(probs, 1, generator=gen))

    @torch.no_grad()
    def stream(self, req: GenerationRequest) -> Iterator[dict[str, Any]]:
        """One sample, token by token. Text deltas are emitted only on complete UTF-8 characters."""
        n_new = min(int(req.max_new_tokens), self.max_cap)
        ids0 = self._prompt_ids(req)
        gen = torch.Generator(device="cpu")
        if req.seed is not None:
            gen.manual_seed(int(req.seed))
        else:
            gen.seed()
        ids = list(ids0)
        stop, emitted = "length", ""
        with self._lock:
            for _ in range(n_new):
                nxt = self._next_token(ids, req, gen)
                if nxt == self.eos:
                    stop = "eos"
                    break
                ids.append(nxt)
                text = self.tok.decode(ids[len(ids0) :])
                if not text.endswith(REPLACEMENT_CHAR) and len(text) > len(emitted):
                    yield {"type": "delta", "text": text[len(emitted) :]}
                    emitted = text
        final = self.tok.decode(ids[len(ids0) :])
        if len(final) > len(emitted):
            yield {"type": "delta", "text": final[len(emitted) :]}
        yield {
            "type": "done",
            "tokens": len(ids) - len(ids0),
            "stop_reason": stop,
            "prompt_tokens": len(ids0),
            "meta": {
                "context_window": self.cfg.context,
                "note": "base LM (not instruction-tuned): continues text",
            },
        }

    def generate(self, req: GenerationRequest) -> GenerationResult:
        return generate_from_stream(self, req, self.model_id)

    @torch.no_grad()
    def score(self, text: str) -> dict[str, Any]:
        """Perplexity of ``text`` under the model (computed now, on this text only)."""
        ids = []
        for line in text.splitlines():
            if line.strip():
                ids += self.tok.encode(line.strip()).ids + [self.eos]
        if len(ids) < 2:
            raise BackendError("text too short to score")
        with self._lock:
            s, n = sequence_nll(self.model, ids)
        return {
            "tokens_scored": n,
            "nll_per_token": s / n,
            "perplexity": perplexity(s, n),
            "note": "computed on the submitted text only; not comparable with the test-set perplexity",
        }


@register_backend("scratch_torch")
def _factory(record: ModelRecord, settings: dict[str, Any]) -> ScratchTorchBackend:
    return ScratchTorchBackend(record, settings)

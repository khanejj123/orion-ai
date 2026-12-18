"""Application service: owns the current registry snapshot, the loaded backends and inference stats."""

from __future__ import annotations

import os
import platform
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orion.studio import STUDIO_VERSION
from orion.studio.backends import BACKENDS, NotServable
from orion.studio.backends.base import GenerationRequest, GenerationResult, InferenceBackend
from orion.studio.backends.tinker_remote import SessionLedger, paid_calls_allowed
from orion.studio.registry.build import StudioConfig, build_registry
from orion.studio.schemas import RegistrySnapshot

STARTED = time.time()


@dataclass
class ModelStats:
    """Latency statistics of the requests served by this process (measured, not estimated)."""

    requests: int = 0
    errors: int = 0
    tokens: int = 0
    total_latency_s: float = 0.0
    last_latency_s: float | None = None
    last_ttft_s: float | None = None
    last_tokens_per_s: float | None = None
    last_error: str | None = None
    load_seconds: float | None = None
    recent: list[dict[str, Any]] = field(default_factory=list)

    def record(self, latency: float, tokens: int, ttft: float | None, stream: bool) -> None:
        self.requests += 1
        self.tokens += tokens
        self.total_latency_s += latency
        self.last_latency_s = latency
        self.last_ttft_s = ttft
        self.last_tokens_per_s = tokens / latency if latency > 0 else None
        self.recent = [
            *self.recent[-49:],
            {
                "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "latency_s": round(latency, 4),
                "ttft_s": None if ttft is None else round(ttft, 4),
                "tokens": tokens,
                "stream": stream,
            },
        ]

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "recent"}
        d["mean_latency_s"] = self.total_latency_s / self.requests if self.requests else None
        d["recent"] = self.recent[-20:]
        return d


class StudioService:
    def __init__(self, cfg: StudioConfig, overrides: dict[str, Any] | None = None) -> None:
        self.cfg = cfg
        self.settings: dict[str, Any] = dict(cfg.inference)
        self.settings["tinker_ledger"] = SessionLedger(
            float(self.settings.get("tinker_session_budget_usd", 1.0))
        )
        self.settings.setdefault("hf_cache_dir", os.environ.get("HF_HOME") or None)
        self.settings.update(overrides or {})
        self._backends: dict[str, InferenceBackend] = {}
        self._loading: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self.stats: dict[str, ModelStats] = {}
        self.snapshot: RegistrySnapshot = build_registry(cfg)

    # ------------------------------------------------------------------ registry
    def refresh(self) -> RegistrySnapshot:
        snap = build_registry(self.cfg)
        with self._lock:
            self.snapshot = snap
            self._backends.clear()  # weights may have changed on disk
        return snap

    def _stats(self, model_id: str) -> ModelStats:
        with self._lock:
            return self.stats.setdefault(model_id, ModelStats())

    # ------------------------------------------------------------------ backends
    def backend(self, model_id: str) -> InferenceBackend:
        rec = self.snapshot.model(model_id)
        if rec is None:
            raise KeyError(model_id)
        if rec.status not in ("available", "possibly_expired") or not rec.backend:
            raise NotServable(f"{model_id} is not servable (status: {rec.status}). " + " ".join(rec.notes))
        with self._lock:
            if model_id in self._backends:
                return self._backends[model_id]
            load_lock = self._loading.setdefault(model_id, threading.Lock())
        with load_lock:  # one load per model; other models stay usable meanwhile
            with self._lock:
                if model_id in self._backends:
                    return self._backends[model_id]
            t0 = time.perf_counter()
            be = BACKENDS[rec.backend](rec, self.settings)
            self._stats(model_id).load_seconds = time.perf_counter() - t0
            with self._lock:
                self._backends[model_id] = be
            return be

    def generate(self, model_id: str, req: GenerationRequest) -> GenerationResult:
        st = self._stats(model_id)
        t0 = time.perf_counter()
        try:
            out = self.backend(model_id).generate(req)
        except Exception as e:
            st.errors += 1
            st.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            raise
        tokens = sum(c.tokens for c in out.completions)
        lat = time.perf_counter() - t0
        st.record(lat, tokens, None, stream=False)
        out.meta = {**out.meta, "tokens_per_s": tokens / out.latency_s if out.latency_s > 0 else None}
        return out

    def stream(self, model_id: str, req: GenerationRequest) -> Iterator[dict[str, Any]]:
        """Events: ``start`` (after the model is loaded), ``delta``*, ``done`` with measured latency,
        time to first token and tokens/s. Errors raise; the API turns them into an ``error`` event."""
        st = self._stats(model_id)
        t_req = time.perf_counter()
        try:
            be = self.backend(model_id)
            load_s = time.perf_counter() - t_req
            yield {"type": "start", "model": model_id, "backend": be.name, "load_s": round(load_s, 3)}
            t0 = time.perf_counter()
            ttft: float | None = None
            done: dict[str, Any] = {}
            sub = GenerationRequest(**{**req.__dict__, "num_samples": 1})
            if hasattr(be, "stream"):
                events: Iterator[dict[str, Any]] = be.stream(sub)
            else:
                events = self._as_stream(be.generate(sub))
            for ev in events:
                if ev["type"] == "delta":
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    yield ev
                elif ev["type"] == "done":
                    done = ev
        except Exception as e:
            st.errors += 1
            st.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            raise
        lat = time.perf_counter() - t0
        tokens = int(done.get("tokens", 0))
        st.record(lat, tokens, ttft, stream=True)
        yield {
            **done,
            "type": "done",
            "latency_s": lat,
            "ttft_s": ttft,
            "tokens_per_s": tokens / lat if lat > 0 else None,
        }

    @staticmethod
    def _as_stream(out: GenerationResult) -> Iterator[dict[str, Any]]:
        c = out.completions[0]
        yield {"type": "delta", "text": c.text}
        yield {
            "type": "done",
            "tokens": c.tokens,
            "stop_reason": c.stop_reason,
            "prompt_tokens": out.prompt_tokens,
            "reasoning": c.reasoning,
            "cost_usd_upper_bound": out.cost_usd_upper_bound,
        }

    def estimate(self, model_id: str, req: GenerationRequest) -> dict[str, Any]:
        be = self.backend(model_id)
        if not hasattr(be, "estimate"):
            return {"model_id": model_id, "usd_upper_bound": 0.0, "note": "local model: free"}
        return be.estimate(req)  # type: ignore[no-any-return]

    def unload(self, model_id: str) -> bool:
        with self._lock:
            return self._backends.pop(model_id, None) is not None

    # ------------------------------------------------------------------ status / monitoring
    def status(self) -> dict[str, Any]:
        ok, why = paid_calls_allowed()
        return {
            "tinker_inference": {"enabled": ok, "reason": why, **self.settings["tinker_ledger"].state()},
            "loaded_backends": sorted(self._backends),
        }

    def system(self) -> dict[str, Any]:
        """Host, runtime and process facts for the Infrastructure page (all measured now)."""
        import importlib.metadata as md

        import torch

        def ver(p: str) -> str | None:
            try:
                return md.version(p)
            except Exception:
                return None

        def disk(path: Path) -> dict[str, Any] | None:
            try:
                u = shutil.disk_usage(path)
                return {"path": str(path), "free_gb": u.free / 1e9, "total_gb": u.total / 1e9}
            except Exception:
                return None

        info: dict[str, Any] = {
            "studio_version": STUDIO_VERSION,
            "pid": os.getpid(),
            "uptime_s": time.time() - STARTED,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "cpu_count": os.cpu_count(),
            "torch": {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "threads": torch.get_num_threads(),
            },
            "packages": {
                p: ver(p)
                for p in (
                    "fastapi",
                    "uvicorn",
                    "transformers",
                    "peft",
                    "tokenizers",
                    "tinker",
                    "huggingface-hub",
                )
            },
            "disks": [
                d
                for d in (
                    disk(self.cfg.root),
                    disk(Path(self.settings["hf_cache_dir"])) if self.settings.get("hf_cache_dir") else None,
                )
                if d
            ],
            "hf_cache_dir": self.settings.get("hf_cache_dir"),
            "env": {
                "ORION_ALLOW_PAID_RUN": os.environ.get("ORION_ALLOW_PAID_RUN") == "1",
                "TINKER_API_KEY_present": bool(
                    os.environ.get("TINKER_API_KEY")
                ),  # presence only, never the value
                "ORION_STUDIO_TOKEN_set": bool(os.environ.get("ORION_STUDIO_TOKEN")),
            },
            "loaded_backends": {
                mid: (be.info() if hasattr(be, "info") else {}) for mid, be in list(self._backends.items())
            },
            "inference_stats": {mid: s.as_dict() for mid, s in self.stats.items()},
        }
        try:
            import psutil

            vm = psutil.virtual_memory()
            proc = psutil.Process()
            info["memory"] = {
                "total_gb": vm.total / 1e9,
                "available_gb": vm.available / 1e9,
                "percent": vm.percent,
                "process_rss_gb": proc.memory_info().rss / 1e9,
            }
            info["cpu_percent"] = psutil.cpu_percent(interval=None)
        except Exception:
            info["memory"] = None
        return info

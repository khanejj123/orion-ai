"""Inference backend interface. A backend serves one registry model; the service picks it from
``ModelRecord.backend``. Add a backend = implement this protocol + register a factory."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from orion.studio.schemas import ModelRecord


class BackendError(RuntimeError):
    status_code = 500


class NotServable(BackendError):
    status_code = 409


class PaidCallRefused(BackendError):
    status_code = 403


class BudgetExhausted(BackendError):
    status_code = 402


@dataclass
class GenerationRequest:
    prompt: str | None = None
    messages: list[dict[str, str]] | None = None
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = None
    num_samples: int = 1
    reasoning_effort: str | float | None = None
    raw: bool = False  # chat models: skip the chat template and continue the prompt as plain text


@dataclass
class Completion:
    text: str
    tokens: int
    stop_reason: str
    reasoning: str | None = None


@dataclass
class GenerationResult:
    model_id: str
    completions: list[Completion]
    prompt_tokens: int
    latency_s: float
    backend: str
    cost_usd_upper_bound: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


class InferenceBackend(Protocol):
    name: str

    def generate(self, req: GenerationRequest) -> GenerationResult: ...

    def info(self) -> dict[str, Any]: ...


class StreamingBackend(InferenceBackend, Protocol):
    def stream(self, req: GenerationRequest) -> Iterator[dict[str, Any]]:
        """Yield ``{"type": "delta", "text": ...}`` events, then one ``{"type": "done", "tokens",
        "stop_reason", "prompt_tokens", ...}`` event. One sample only."""
        ...


def generate_from_stream(
    backend: StreamingBackend, req: GenerationRequest, model_id: str
) -> GenerationResult:
    """``generate`` for backends that implement ``stream`` (one stream per requested sample)."""
    import time

    t0 = time.perf_counter()
    outs: list[Completion] = []
    prompt_tokens = 0
    meta: dict[str, Any] = {}
    for i in range(max(1, req.num_samples)):
        sub = GenerationRequest(**{**req.__dict__, "num_samples": 1})
        if req.seed is not None:
            sub.seed = req.seed + i
        text: list[str] = []
        done: dict[str, Any] = {}
        for ev in backend.stream(sub):
            if ev["type"] == "delta":
                text.append(ev["text"])
            elif ev["type"] == "done":
                done = ev
        prompt_tokens = int(done.get("prompt_tokens", 0))
        meta = done.get("meta", meta)
        outs.append(
            Completion(
                text="".join(text),
                tokens=int(done.get("tokens", 0)),
                stop_reason=str(done.get("stop_reason", "unknown")),
                reasoning=done.get("reasoning"),
            )
        )
    return GenerationResult(
        model_id=model_id,
        completions=outs,
        prompt_tokens=prompt_tokens,
        latency_s=time.perf_counter() - t0,
        backend=backend.name,
        meta=meta,
    )


BackendFactory = Callable[[ModelRecord, dict[str, Any]], InferenceBackend]
BACKENDS: dict[str, BackendFactory] = {}


def register_backend(name: str) -> Callable[[BackendFactory], BackendFactory]:
    def deco(f: BackendFactory) -> BackendFactory:
        BACKENDS[name] = f
        return f

    return deco

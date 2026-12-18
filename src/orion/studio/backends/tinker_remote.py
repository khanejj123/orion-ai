"""Remote backend for Tinker models (base weights or LoRA sampler checkpoints ``tinker://...``).

Sampling on Tinker is billed per token (except the Inkling-2-Mini free tier). Every call is gated:

1. ``ORION_ALLOW_PAID_RUN=1`` must be set in the server environment (explicit opt-in);
2. ``TINKER_API_KEY`` must be present in the environment. The Studio never reads, logs, stores or
   returns the key: only the Tinker SDK reads it. Set it with ``getpass``/a secret manager, never in a file;
3. a per-process session budget (``tinker_session_budget_usd``) is checked against a worst-case
   estimate *before* each call (every sample reaches ``max_tokens``, x1.15 retry x1.25 safety, as in the
   notebooks), then the actual sampled tokens are committed. It is a local estimate, not a provider limit.

Chat formatting for GPT-OSS uses ``harmony.HarmonyRenderer``, a token-exact re-implementation of the
Tinker Cookbook renderer ``gpt_oss_low_reasoning`` used by the ORION GPT-OSS notebooks, with the
tokenizer served by Tinker for the model. Other renderers (Inkling ``tml_v0``, Nemotron) need the
optional ``tml-renderers`` package.

``estimate`` computes the prompt size and the worst-case cost of a request with the public tokenizer,
without any call to Tinker (free).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from orion.studio.backends.base import (
    BackendError,
    BudgetExhausted,
    Completion,
    GenerationRequest,
    GenerationResult,
    NotServable,
    PaidCallRefused,
    register_backend,
)
from orion.studio.backends.harmony import EFFORTS, HarmonyRenderer
from orion.studio.schemas import ModelRecord

RETRY_FACTOR, SAFETY_FACTOR = 1.15, 1.25


@dataclass
class SessionLedger:
    """Process-wide spend estimate for Studio inference (separate from the notebooks' ledger)."""

    budget_usd: float
    committed_usd: float = 0.0
    calls: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def reserve(self, upper_bound: float) -> None:
        with self._lock:
            if self.committed_usd + upper_bound > self.budget_usd + 1e-12:
                raise BudgetExhausted(
                    f"request upper bound ${upper_bound:.4f} exceeds the remaining Studio session budget "
                    f"${self.budget_usd - self.committed_usd:.4f} (inference.tinker_session_budget_usd)"
                )

    def commit(self, model_id: str, usd: float, prompt_tokens: int, sampled_tokens: int) -> None:
        with self._lock:
            self.committed_usd += usd
            self.calls += 1
            self.log.append(
                {
                    "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "model": model_id,
                    "usd_estimate": round(usd, 6),
                    "prompt_tokens": prompt_tokens,
                    "sampled_tokens": sampled_tokens,
                }
            )

    def state(self) -> dict[str, Any]:
        return {
            "budget_usd": self.budget_usd,
            "committed_usd_estimate": round(self.committed_usd, 6),
            "calls": self.calls,
            "recent": self.log[-20:],
            "note": "local conservative estimate for Studio inference only; "
            "check the Tinker console for billing",
        }


def paid_calls_allowed() -> tuple[bool, str]:
    if os.environ.get("ORION_ALLOW_PAID_RUN") != "1":
        return False, "Tinker inference disabled: start the server with ORION_ALLOW_PAID_RUN=1 to opt in."
    if not os.environ.get("TINKER_API_KEY"):
        return (
            False,
            "TINKER_API_KEY is not set in the server environment (enter it with getpass; never in a file).",
        )
    return True, "enabled"


def make_renderer(kind: str, effort: str | float | None) -> Any:
    """Renderers other than Harmony come from the optional ``tml-renderers`` package."""
    try:
        from tml_renderers import renderers as R
    except ImportError as e:
        raise NotServable(
            f"renderer {kind!r} needs the 'tml-renderers' package (>=0.5.2), which is not installed. "
            "GPT-OSS models do not need it."
        ) from e
    if kind == "tml_v0":
        e = 0.5 if effort is None else float(effort)
        if not 0.0 <= e < 1.0:
            raise BackendError("Inkling thinking effort must be in [0, 1)")
        return R.Inkling2(effort=e)
    if kind == "nemotron3":
        return R.Nemotron3()
    raise NotServable(f"no renderer for {kind!r}")


def _effort(effort: str | float | None) -> str:
    eff = str(effort or "low")
    if eff not in EFFORTS:
        raise BackendError("GPT-OSS reasoning effort must be low, medium or high")
    return eff


class TinkerBackend:
    name = "tinker"

    def __init__(self, record: ModelRecord, settings: dict[str, Any]) -> None:
        sv = record.serving
        self.model_id = record.id
        self.renderer_kind = sv["renderer"]
        self.base_model = sv["tinker_base_model"]
        self.model_path = sv.get("model_path")
        self.prices = sv.get("prices_usd_per_mtok") or {}
        if not self.prices:
            raise NotServable(f"{record.id}: no price card; refusing to call a billed service without one")
        self.ledger: SessionLedger = settings["tinker_ledger"]
        self.max_tokens_cap = int(settings.get("tinker_max_tokens_cap", 2048))
        self._service_factory = settings.get("tinker_service_factory")
        self._public_tokenizer_factory = settings.get("tinker_public_tokenizer_factory")
        self._client: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        ok, why = paid_calls_allowed()
        return {
            "backend": self.name,
            "base_model": self.base_model,
            "model_path": self.model_path,
            "renderer": self.renderer_kind,
            "prices_usd_per_mtok": self.prices,
            "enabled": ok,
            "status": why,
        }

    def _sampling_client(self) -> Any:
        with self._lock:
            if self._client is None:
                if self._service_factory is not None:
                    service = self._service_factory()
                else:
                    import tinker

                    service = tinker.ServiceClient()  # the SDK reads TINKER_API_KEY itself
                if self.model_path:
                    self._client = service.create_sampling_client(model_path=self.model_path)
                else:
                    self._client = service.create_sampling_client(base_model=self.base_model)
            return self._client

    def _usd(self, prefill: int, sample: int) -> float:
        return (prefill * self.prices["prefill"] + sample * self.prices["sample"]) / 1e6

    def _messages(self, req: GenerationRequest) -> list[dict[str, str]]:
        return req.messages or [{"role": "user", "content": req.prompt or ""}]

    def _public_tokenizer(self) -> Any:
        """The model's public tokenizer from the Hugging Face Hub (free; used for estimates only)."""
        if self._tokenizer is None:
            if self._public_tokenizer_factory is not None:
                self._tokenizer = self._public_tokenizer_factory()
            else:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        return self._tokenizer

    def estimate(self, req: GenerationRequest) -> dict[str, Any]:
        """Prompt tokens and worst-case cost of ``req``, computed locally. No Tinker call, free."""
        n = max(1, int(req.num_samples))
        max_tokens = min(int(req.max_new_tokens), self.max_tokens_cap)
        if self.renderer_kind != "harmony":
            raise NotServable("cost estimates are implemented for Harmony (GPT-OSS) models only")
        prompt = HarmonyRenderer(self._public_tokenizer(), _effort(req.reasoning_effort)).prompt_tokens(
            self._messages(req)
        )
        ub = self._usd(len(prompt) * n, n * max_tokens) * RETRY_FACTOR * SAFETY_FACTOR
        ok, why = paid_calls_allowed()
        return {
            "model_id": self.model_id,
            "prompt_tokens": len(prompt),
            "num_samples": n,
            "max_tokens": max_tokens,
            "usd_upper_bound": ub,
            "prices_usd_per_mtok": self.prices,
            "session_remaining_usd": self.ledger.budget_usd - self.ledger.committed_usd,
            "enabled": ok,
            "status": why,
            "note": "worst case: every sample reaches max_tokens, x1.15 retry x1.25 safety; no call was made",
        }

    def generate(self, req: GenerationRequest) -> GenerationResult:
        ok, why = paid_calls_allowed()
        if not ok:
            raise PaidCallRefused(why)
        import tinker

        msgs = self._messages(req)
        client = None
        if self.renderer_kind == "harmony":
            effort = _effort(req.reasoning_effort)
            client = self._sampling_client()  # creating a client is a metadata call, not billed
            renderer: Any = HarmonyRenderer(client.get_tokenizer(), effort)
            prompt = renderer.prompt_tokens(msgs)
            stop: list[Any] = list(renderer.stop_tokens())
        else:
            from tml_renderers import chat as tml_chat

            r = make_renderer(self.renderer_kind, req.reasoning_effort)
            spans, parser = r.render_for_completion(tml_chat.MessageList.from_openai_chat_dicts(msgs))
            prompt = [t for s in spans for t in s.span.tokens]
            stop = list(r.stop())
        max_tokens = min(int(req.max_new_tokens), self.max_tokens_cap)
        n = max(1, int(req.num_samples))
        ub = self._usd(len(prompt) * n, n * max_tokens) * RETRY_FACTOR * SAFETY_FACTOR
        self.ledger.reserve(ub)
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=float(req.temperature),
            stop=stop,
            seed=req.seed,
            top_k=int(req.top_k) if req.top_k else -1,
            top_p=float(req.top_p) if req.top_p else 1.0,
        )
        t0 = time.perf_counter()
        try:
            resp = (
                (client or self._sampling_client())
                .sample(prompt=tinker.ModelInput.from_ints(prompt), num_samples=n, sampling_params=params)
                .result()
            )
        except Exception as e:
            # a failed call may still have been billed: commit the worst case, as the notebooks do
            self.ledger.commit(self.model_id, ub, len(prompt) * n, 0)
            raise BackendError(f"Tinker sampling failed: {type(e).__name__}: {str(e)[:200]}") from e
        outs = []
        sampled = 0
        for seq in resp.sequences:
            toks = list(seq.tokens)
            sampled += len(toks)
            if self.renderer_kind == "harmony":
                text, reasoning, _ = renderer.parse(toks)
            else:
                thinking, final = [], []
                try:
                    for m in parser.parse_tokens(toks).messages:
                        kind = type(m.content).__name__
                        if kind == "Thinking":
                            thinking.append(m.content.text or "")
                        elif kind == "Text":
                            final.append(m.content.text or "")
                    text = "\n".join(final)
                except Exception:
                    text = r.tokenizer.decode(toks)
                reasoning = "\n".join(thinking) or None
            outs.append(
                Completion(
                    text=text,
                    tokens=len(toks),
                    stop_reason=str(seq.stop_reason),
                    reasoning=reasoning or None,
                )
            )
        usd = self._usd(len(prompt) * n, sampled) * RETRY_FACTOR
        self.ledger.commit(self.model_id, usd, len(prompt) * n, sampled)
        return GenerationResult(
            model_id=self.model_id,
            completions=outs,
            prompt_tokens=len(prompt),
            latency_s=time.perf_counter() - t0,
            backend=self.name,
            cost_usd_upper_bound=usd,
            meta={
                "model_path": self.model_path,
                "base_model": self.base_model,
                "renderer": self.renderer_kind,
                "streaming": "Tinker returns complete samples: the answer is sent in one piece",
            },
        )

    def stream(self, req: GenerationRequest) -> Iterator[dict[str, Any]]:
        """Tinker sampling is not incremental: one delta with the whole answer, then ``done``."""
        out = self.generate(GenerationRequest(**{**req.__dict__, "num_samples": 1}))
        c = out.completions[0]
        yield {"type": "delta", "text": c.text}
        yield {
            "type": "done",
            "tokens": c.tokens,
            "stop_reason": c.stop_reason,
            "prompt_tokens": out.prompt_tokens,
            "reasoning": c.reasoning,
            "cost_usd_upper_bound": out.cost_usd_upper_bound,
            "meta": out.meta,
        }


@register_backend("tinker")
def _factory(record: ModelRecord, settings: dict[str, Any]) -> TinkerBackend:
    return TinkerBackend(record, settings)

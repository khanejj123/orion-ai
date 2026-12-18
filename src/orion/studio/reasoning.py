"""Reasoning Studio: one problem, one model, a decoding strategy, and the extracted answers.

Prompt templates reproduce the training prompts of each model family:

``orion_math``   GPT-OSS notebooks (``PROMPT_TEMPLATE``): reason step by step, answer in ``\\boxed{}``.
``gsm8k_qlora``  ORION_02 QLoRA notebook: system prompt + question, final number after ``####``.
``raw``          the text as given; the answer is the last ``\\boxed{}``, ``####`` line or number.

Strategies: ``greedy`` (1 sample, temperature 0) or ``self_consistency`` (k samples, majority vote
over normalised answers; Wang et al. 2023). Nothing is cached or invented: every sample shown is the
model's output for this request.
"""

from __future__ import annotations

import concurrent.futures as cf
from collections.abc import Callable
from typing import Any

from orion.reasoning.answer_extraction import extract_boxed, extract_gsm8k
from orion.reasoning.math_verify import is_equivalent, normalize_answer
from orion.reasoning.strategies import majority_vote
from orion.studio.backends.base import GenerationRequest
from orion.studio.backends.harmony import ORION_MATH_TEMPLATE
from orion.studio.registry.ingest.qlora_nb02 import GSM8K_SYSTEM

Extractor = Callable[[str], "str | None"]


def _lenient(text: str) -> str | None:
    return extract_boxed(text) or extract_gsm8k(text, strict=False)


TEMPLATES: dict[str, dict[str, Any]] = {
    "orion_math": {
        "label": "ORION math (\\boxed{}), GPT-OSS training prompt",
        "extract": extract_boxed,
    },
    "gsm8k_qlora": {
        "label": "GSM8K '####' (QLoRA training prompt)",
        "extract": lambda t: extract_gsm8k(t, strict=False),
    },
    "raw": {"label": "raw text", "extract": _lenient},
}


def _canonical(ans: str | None) -> str | None:
    """Cheap, bounded normalisation (no SymPy simplify: request threads cannot be interrupted)."""
    if ans is None:
        return None
    try:
        return normalize_answer(ans).replace(" ", "")
    except Exception:
        return ans.strip()


def _equivalent(pred: str | None, gold: str, timeout_s: float = 3.0) -> bool | None:
    if pred is None:
        return False
    if _canonical(pred) == _canonical(gold):
        return True
    with cf.ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(is_equivalent, pred, gold)
        try:
            return bool(fut.result(timeout=timeout_s))
        except cf.TimeoutError:
            return None  # undecided within the time limit


def build_request(
    template: str,
    problem: str,
    *,
    strategy: str,
    k: int,
    temperature: float,
    max_new_tokens: int,
    seed: int | None,
    reasoning_effort: str | None,
) -> GenerationRequest:
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}")
    n, temp = (1, 0.0) if strategy == "greedy" else (k, temperature)
    req = GenerationRequest(
        max_new_tokens=max_new_tokens,
        temperature=temp,
        num_samples=n,
        seed=seed,
        reasoning_effort=reasoning_effort,
    )
    if template == "orion_math":
        req.messages = [{"role": "user", "content": ORION_MATH_TEMPLATE.format(problem=problem)}]
    elif template == "gsm8k_qlora":
        req.messages = [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": problem}]
    else:
        req.prompt = problem
        req.raw = True
    return req


def solve(service: Any, model_id: str, body: dict[str, Any]) -> dict[str, Any]:
    rec = service.snapshot.model(model_id)
    if rec is None:
        raise KeyError(model_id)
    template = body.get("template") or rec.serving.get("prompt_template") or "raw"
    strategy = body.get("strategy", "greedy")
    req = build_request(
        template,
        body["problem"],
        strategy=strategy,
        k=int(body.get("k", 5)),
        temperature=float(body.get("temperature", 0.7)),
        max_new_tokens=int(body.get("max_new_tokens", 512)),
        seed=body.get("seed"),
        reasoning_effort=body.get("reasoning_effort"),
    )
    out = service.generate(model_id, req)
    extract: Extractor = TEMPLATES[template]["extract"]
    answers = [extract(c.text or "") for c in out.completions]
    final, shares = majority_vote(answers, _canonical)
    gold = body.get("gold")
    samples = []
    for c, a in zip(out.completions, answers, strict=True):
        samples.append(
            {
                "text": c.text,
                "reasoning": c.reasoning,
                "answer": a,
                "tokens": c.tokens,
                "stop_reason": c.stop_reason,
                "correct": _equivalent(a, gold) if gold else None,
            }
        )
    return {
        "model": model_id,
        "template": template,
        "template_label": TEMPLATES[template]["label"],
        "strategy": strategy if strategy == "greedy" else f"self_consistency@{len(samples)}",
        "answer": final,
        "vote_shares": shares,
        "agreement": max(shares.values()) if shares else None,
        "no_answer": sum(a is None for a in answers),
        "correct": _equivalent(final, gold) if gold else None,
        "samples": samples,
        "latency_s": out.latency_s,
        "prompt_tokens": out.prompt_tokens,
        "cost_usd_upper_bound": out.cost_usd_upper_bound,
        "backend": out.backend,
    }

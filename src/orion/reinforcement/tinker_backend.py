"""Tinker (Thinking Machines) backend helpers for remote LoRA RL — audited against
``tinker`` SDK 0.43.0 (installed and inspected 2026-12-12) and the public loss docs.

Facts this module relies on (verified in the SDK source / docs):
* Loss functions: ``cross_entropy, importance_sampling, ppo, cispo, dro, gspo,
  stable_reinforce, custom`` (``tinker.types.LossFnType``).
* RL losses take exactly ``target_tokens``, ``logprobs`` (sampler log-probs) and
  ``advantages``; passing ``weights`` is rejected by the server.
* ``ppo`` clips the per-token ratio; thresholds via
  ``loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}`` (ratio bounds,
  not epsilons).
* All losses SUM over tokens (no normalisation) -> long completions get more weight. To
  obtain a token-mean / Dr.GRPO normalisation, scale the advantages (see ``advantage_scale``).
* No built-in KL term: add a KL penalty to the advantages using reference log-probs
  (``SamplingClient.compute_logprobs`` on the base model).

Paid-run guard: nothing here contacts the service. Scripts must call
``require_paid_opt_in()`` (env ``ORION_ALLOW_PAID_RUN=1``) and use ``BudgetGuard`` to cap the
number of sampled and trained tokens before every remote call. Token caps bound usage; they
are not a monetary limit — check current pricing in the Tinker console. Never print or log
API keys.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


class BudgetExceeded(RuntimeError):
    pass


def require_paid_opt_in() -> None:
    if os.environ.get("ORION_ALLOW_PAID_RUN") != "1":
        raise PermissionError(
            "Paid Tinker run refused: set ORION_ALLOW_PAID_RUN=1 after checking pricing/budget."
        )
    if not os.environ.get("TINKER_API_KEY"):
        raise PermissionError("TINKER_API_KEY is not set (use a notebook secret, never hard-code it).")


@dataclass
class BudgetGuard:
    max_sampled_tokens: int
    max_trained_tokens: int
    max_steps: int
    sampled_tokens: int = 0
    trained_tokens: int = 0
    steps: int = 0
    log: list[dict[str, int]] = field(default_factory=list)

    def charge_sampling(self, n_prompts: int, prompt_len: int, n_samples: int, max_new_tokens: int) -> None:
        """Reserve the *worst case* before the call (prompt + max completion per sample)."""
        cost = n_prompts * n_samples * (prompt_len + max_new_tokens)
        if self.sampled_tokens + cost > self.max_sampled_tokens:
            raise BudgetExceeded(
                f"sampling would exceed budget ({self.sampled_tokens + cost} > {self.max_sampled_tokens})"
            )
        self.sampled_tokens += cost

    def charge_training(self, n_tokens: int) -> None:
        if self.trained_tokens + n_tokens > self.max_trained_tokens:
            raise BudgetExceeded("training would exceed the token budget")
        self.trained_tokens += n_tokens

    def next_step(self) -> None:
        if self.steps >= self.max_steps:
            raise BudgetExceeded("max_steps reached")
        self.steps += 1
        self.log.append({"step": self.steps, "sampled": self.sampled_tokens, "trained": self.trained_tokens})


def advantage_scale(
    n_completion_tokens: int, mode: str, max_len: int | None = None, total_tokens: int | None = None
) -> float:
    """Factor turning Tinker's token-SUM into the desired aggregation.

    * ``"sum"``: 1 (Tinker default).
    * ``"seq_mean_token_mean"``: 1 / |o_i| (original GRPO).
    * ``"seq_mean_token_sum_norm"``: 1 / max_len (Dr. GRPO).
    * ``"token_mean"``: 1 / total_tokens_in_batch (DAPO).
    """
    if mode == "sum":
        return 1.0
    if mode == "seq_mean_token_mean":
        return 1.0 / max(1, n_completion_tokens)
    if mode == "seq_mean_token_sum_norm":
        assert max_len is not None
        return 1.0 / max_len
    if mode == "token_mean":
        assert total_tokens is not None
        return 1.0 / max(1, total_tokens)
    raise ValueError(mode)


def rl_datum_fields(
    prompt_tokens: list[int],
    completion_tokens: list[int],
    sampled_logprobs: list[float],
    advantage: float,
    scale: float = 1.0,
    ref_logprobs: list[float] | None = None,
    kl_coef: float = 0.0,
) -> dict[str, Any]:
    """Build the (model_input tokens, loss_fn_inputs) of one RL datum, SDK-independent.

    Next-token alignment: input = full[:-1], targets = full[1:]. Prompt positions (P - 1 of
    them) get advantage 0 and a placeholder log-prob 0, so they contribute nothing.
    Optional per-token KL penalty (k1 estimator): A_t <- A - beta * (logp_t - ref_logp_t).
    """
    if len(completion_tokens) != len(sampled_logprobs):
        raise ValueError("completion_tokens and sampled_logprobs must have the same length")
    if not prompt_tokens or not completion_tokens:
        raise ValueError("empty prompt or completion")
    full = prompt_tokens + completion_tokens
    adv = [advantage * scale] * len(completion_tokens)
    if ref_logprobs is not None and kl_coef > 0:
        if len(ref_logprobs) != len(completion_tokens):
            raise ValueError("ref_logprobs length mismatch")
        adv = [
            a - kl_coef * scale * (lp - rl)
            for a, lp, rl in zip(adv, sampled_logprobs, ref_logprobs, strict=True)
        ]
    pad = [0.0] * (len(prompt_tokens) - 1)
    out: dict[str, list[Any]] = {
        "input_tokens": full[:-1],
        "target_tokens": full[1:],
        "logprobs": pad + list(sampled_logprobs),
        "advantages": pad + adv,
    }
    assert (
        len(out["input_tokens"])
        == len(out["target_tokens"])
        == len(out["logprobs"])
        == len(out["advantages"])
    )
    return out


def to_tinker_datum(fields_: dict[str, Any]) -> Any:
    """Convert :func:`rl_datum_fields` output to ``tinker.Datum`` (requires ``tinker``)."""
    import tinker

    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(fields_["input_tokens"]),
        loss_fn_inputs={k: fields_[k] for k in ("target_tokens", "logprobs", "advantages")},
    )


def ppo_loss_config(clip_eps_low: float = 0.2, clip_eps_high: float = 0.28) -> dict[str, float]:
    """Tinker ``ppo`` thresholds are ratio bounds: [1 - eps_low, 1 + eps_high]."""
    return {"clip_low_threshold": 1.0 - clip_eps_low, "clip_high_threshold": 1.0 + clip_eps_high}

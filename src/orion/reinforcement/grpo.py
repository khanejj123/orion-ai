r"""Group-relative policy optimisation objectives (pure PyTorch, model-agnostic).

For a prompt q, G completions :math:`o_1..o_G` are sampled from :math:`\pi_{old}` and scored
with a verifiable reward :math:`r_i`.

Advantages (``advantage_mode``):
* ``"grpo"`` (Shao et al. 2024): :math:`\hat A_i = (r_i - \bar r) / (\mathrm{std}(r) + \epsilon)`.
* ``"drgrpo"`` (Liu et al. 2025, Dr. GRPO): :math:`\hat A_i = r_i - \bar r` (no std scaling,
  which otherwise up-weights near-solved / near-impossible prompts).
* ``"rloo"`` (Ahmadian et al. 2024): leave-one-out baseline, :math:`r_i - \frac{1}{G-1}\sum_{j\ne i} r_j`.

Per-token surrogate with ratio :math:`\rho_t = \pi_\theta(o_t)/\pi_{old}(o_t)`:

* ``objective="grpo"``: :math:`\min(\rho_t \hat A, \mathrm{clip}(\rho_t, 1-\epsilon_l, 1+\epsilon_h)\hat A)`
  (PPO clipping; :math:`\epsilon_h > \epsilon_l` is DAPO's "clip-higher").
* ``objective="pg"``: simplified REINFORCE with group baseline, :math:`\hat A \log\pi_\theta(o_t)`
  (no ratio, no clipping). Valid only on-policy (one gradient step per batch). This is what the
  original Tinker notebook effectively does with ``importance_sampling``; it is NOT full GRPO.

KL regularisation to a frozen reference policy uses the unbiased, non-negative "k3"
estimator (Schulman 2020): :math:`\mathrm{KL} \approx e^{\delta} - \delta - 1`,
:math:`\delta = \log\pi_{ref} - \log\pi_\theta`, weighted by ``kl_coef`` (β). β = 0 is
common in recent RLVR work (DAPO, Dr. GRPO); keep it > 0 when drift from the base model
must be bounded.

Token aggregation (``loss_agg``):
* ``"seq_mean_token_mean"``: original GRPO — mean over tokens of each sequence, then over
  sequences (long answers get less weight per token -> length bias).
* ``"token_mean"``: DAPO — mean over all tokens in the batch.
* ``"seq_mean_token_sum_norm"``: Dr. GRPO — sum over tokens divided by a constant
  ``max_len`` (no length bias).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def group_advantages(rewards: torch.Tensor, mode: str = "grpo", eps: float = 1e-6) -> torch.Tensor:
    """``rewards`` ``(n_groups, G)`` -> advantages of the same shape."""
    if rewards.dim() != 2:
        raise ValueError("rewards must be (n_groups, group_size)")
    mean = rewards.mean(dim=1, keepdim=True)
    if mode == "grpo":
        return (rewards - mean) / (rewards.std(dim=1, keepdim=True, unbiased=True) + eps)
    if mode == "drgrpo":
        return rewards - mean
    if mode == "rloo":
        g = rewards.size(1)
        if g < 2:
            raise ValueError("RLOO needs group_size >= 2")
        return (rewards - mean) * g / (g - 1)
    raise ValueError(f"unknown advantage mode {mode}")


@dataclass
class LossOutput:
    loss: torch.Tensor
    clip_frac: float
    approx_kl_old: float
    kl_ref: float
    mean_ratio: float


def _aggregate(per_token: torch.Tensor, mask: torch.Tensor, mode: str, max_len: int | None) -> torch.Tensor:
    if mode == "token_mean":
        return (per_token * mask).sum() / mask.sum().clamp_min(1)
    if mode == "seq_mean_token_mean":
        per_seq = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return per_seq.mean()
    if mode == "seq_mean_token_sum_norm":
        norm = max_len if max_len is not None else per_token.size(1)
        return ((per_token * mask).sum(dim=1) / norm).mean()
    raise ValueError(f"unknown loss_agg {mode}")


def policy_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    objective: str = "grpo",
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    ref_logp: torch.Tensor | None = None,
    kl_coef: float = 0.0,
    loss_agg: str = "token_mean",
    max_len: int | None = None,
) -> LossOutput:
    """All token tensors are ``(B, L)``; ``advantages`` is ``(B,)`` (one per sequence)
    or ``(B, L)``. ``mask`` is 1 on completion tokens, 0 on padding."""
    mask = mask.to(logp.dtype)
    adv = advantages.unsqueeze(1) if advantages.dim() == 1 else advantages
    log_ratio = logp - old_logp.detach()
    ratio = torch.exp(log_ratio)
    if objective == "grpo":
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - clip_low, 1 + clip_high) * adv
        per_token = -torch.minimum(unclipped, clipped)
        clipped_mask = (unclipped != clipped).to(logp.dtype)
    elif objective == "pg":
        per_token = -adv * logp
        clipped_mask = torch.zeros_like(logp)
    else:
        raise ValueError(f"unknown objective {objective}")
    kl_ref_val = torch.zeros((), device=logp.device)
    if ref_logp is not None and kl_coef > 0:
        delta = ref_logp.detach() - logp
        kl = torch.exp(delta) - delta - 1
        per_token = per_token + kl_coef * kl
        kl_ref_val = (kl * mask).sum() / mask.sum().clamp_min(1)
    loss = _aggregate(per_token, mask, loss_agg, max_len)
    with torch.no_grad():
        n = mask.sum().clamp_min(1)
        approx_kl = ((torch.exp(-log_ratio) + log_ratio - 1) * mask).sum() / n
        return LossOutput(
            loss=loss,
            clip_frac=float((clipped_mask * mask).sum() / n),
            approx_kl_old=float(approx_kl),
            kl_ref=float(kl_ref_val),
            mean_ratio=float((ratio * mask).sum() / n),
        )

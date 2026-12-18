"""Experimental sparse Mixture-of-Experts feed-forward layer (top-k, dropless).

References: Shazeer et al. 2017 (sparsely-gated MoE), Fedus et al. 2021 (Switch
load-balancing loss), Zoph et al. 2022 (ST-MoE router z-loss), Jiang et al. 2024
(Mixtral top-2 with renormalised weights), Dai et al. 2024 (DeepSeekMoE shared experts).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from orion.model.mlp import SwiGLU


@dataclass
class RouterStats:
    """Detached routing statistics for monitoring (per forward pass)."""

    tokens_per_expert: torch.Tensor  # (E,) fraction of routed assignments per expert
    mean_router_prob: torch.Tensor  # (E,)
    aux_loss: torch.Tensor
    z_loss: torch.Tensor


class MoEFeedForward(nn.Module):
    r"""Top-k routed SwiGLU experts (+ optional always-on shared experts).

    For token :math:`x`, router logits :math:`r = W_r x \in \mathbb{R}^E`,
    :math:`p = \mathrm{softmax}(r)`. Let :math:`\mathcal{T}` be the top-k indices; the
    output is :math:`\sum_{e \in \mathcal{T}} \tilde p_e\, E_e(x) + \sum_s S_s(x)` with
    :math:`\tilde p_e = p_e / \sum_{e' \in \mathcal{T}} p_{e'}`.

    Auxiliary losses (returned, not added here):

    * Load balancing (Switch): :math:`E \sum_e f_e P_e`, where :math:`f_e` is the fraction of
      the :math:`N k` assignments sent to expert ``e`` and :math:`P_e` the mean router
      probability. Equals 1 under perfect balance (its minimum for uniform routing).
    * Router z-loss: :math:`\mathrm{mean}(\mathrm{logsumexp}(r)^2)`, keeps logits small.

    The implementation is *dropless* (no capacity factor): every token is processed by its
    k experts via gather / ``index_add_``. This is exact but not the fastest GPU kernel;
    grouped-GEMM kernels (e.g. MegaBlocks) are a later optimisation.
    """

    def __init__(
        self,
        d_model: int,
        hidden: int,
        n_experts: int,
        top_k: int,
        n_shared: int = 0,
        bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d_model, hidden, bias, dropout) for _ in range(n_experts)])
        self.shared = nn.ModuleList([SwiGLU(d_model, hidden, bias, dropout) for _ in range(n_shared)])
        self.last_stats: RouterStats | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(output, load_balance_loss, z_loss)``."""
        shape = x.shape
        flat = x.reshape(-1, shape[-1])  # (N, d)
        n_tokens = flat.size(0)
        logits = self.router(flat).float()  # (N, E)
        probs = logits.softmax(dim=-1)
        top_p, top_i = probs.topk(self.top_k, dim=-1)  # (N, k)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        flat_expert = top_i.reshape(-1)  # (N*k,)
        flat_token = torch.arange(n_tokens, device=x.device).repeat_interleave(self.top_k)
        flat_weight = top_p.reshape(-1)
        for e, expert in enumerate(self.experts):
            sel = (flat_expert == e).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            tok = flat_token[sel]
            y = expert(flat[tok]) * flat_weight[sel].unsqueeze(-1).to(flat.dtype)
            out.index_add_(0, tok, y)
        for shared in self.shared:
            out = out + shared(flat)

        counts = torch.bincount(flat_expert, minlength=self.n_experts).to(probs.dtype)
        frac = counts / (n_tokens * self.top_k)
        mean_prob = probs.mean(dim=0)
        lb_loss = self.n_experts * (frac.detach() * mean_prob).sum()
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
        self.last_stats = RouterStats(frac.detach(), mean_prob.detach(), lb_loss.detach(), z_loss.detach())
        return out.view(shape), lb_loss, z_loss


def expert_load_cv(stats: RouterStats) -> float:
    """Coefficient of variation of expert load (0 = perfectly balanced)."""
    f = stats.tokens_per_expert
    return float(f.std(unbiased=False) / f.mean().clamp_min(1e-9))


__all__ = ["MoEFeedForward", "RouterStats", "expert_load_cv"]

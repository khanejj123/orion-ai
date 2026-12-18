"""Local GRPO / RLVR trainer for ORION models (runs on CPU or a single GPU).

Loop per step (explicit budgets, never unbounded):
  1. sample ``prompts_per_step`` prompts, ``group_size`` completions each (KV-cached sampling);
  2. score with a verifiable reward; group-relative advantages; drop zero-variance groups;
  3. recompute old log-probs (no grad) and reference log-probs (if β > 0);
  4. ``ppo_epochs`` passes of minibatch updates with the clipped (or simplified PG) objective;
  5. log reward / accuracy / length / clip fraction / KL / entropy + hacking-monitor warnings;
  6. periodic held-out evaluation (greedy, verified) and checkpointing.

Stops at ``max_steps``, ``max_rollout_tokens`` or ``max_wall_time_s``, whichever comes first.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from orion.inference.generate import generate
from orion.model.transformer import OrionTransformer
from orion.reinforcement.grpo import group_advantages, policy_loss
from orion.reinforcement.hacking import HackingMonitor
from orion.rewards.math_rewards import RewardResult


class TextTokenizer(Protocol):
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


@dataclass
class GRPOConfig:
    group_size: int = 8
    prompts_per_step: int = 8
    max_new_tokens: int = 32
    temperature: float = 1.0
    lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ppo_epochs: int = 1
    minibatch_size: int = 32
    objective: str = "grpo"  # grpo | pg
    advantage_mode: str = "grpo"  # grpo | drgrpo | rloo
    loss_agg: str = "token_mean"
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_coef: float = 0.0
    skip_zero_var_groups: bool = True
    max_steps: int = 50
    max_rollout_tokens: int = 2_000_000
    max_wall_time_s: float = 3600.0
    eval_interval: int = 10
    save_interval: int = 0
    seed: int = 0
    out_dir: str = "experiments/grpo"


@dataclass
class Rollout:
    prompt_idx: int
    tokens: torch.Tensor  # (P + L,)
    prompt_len: int
    mask: torch.Tensor  # (L,)
    text: str
    truncated: bool
    reward: RewardResult


def _completion_logprobs(
    model: OrionTransformer, seqs: torch.Tensor, prompt_len: int, temperature: float
) -> torch.Tensor:
    """Log-probs ``(B, L)`` of completion tokens under ``model`` with the sampling temperature."""
    logits, _ = model(seqs[:, :-1])
    logits = logits[:, prompt_len - 1 :].float() / max(temperature, 1e-6)
    targets = seqs[:, prompt_len:]
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


class LocalGRPOTrainer:
    def __init__(
        self,
        policy: OrionTransformer,
        tokenizer: TextTokenizer,
        eos_id: int,
        train_items: Sequence[dict[str, Any]],
        reward_fn: Callable[[str, dict[str, Any], bool], RewardResult],
        cfg: GRPOConfig,
        eval_items: Sequence[dict[str, Any]] | None = None,
        prompt_fn: Callable[[dict[str, Any]], str] = lambda it: str(it["prompt"]),
    ) -> None:
        self.policy, self.tok, self.eos_id = policy, tokenizer, eos_id
        self.items, self.eval_items = list(train_items), list(eval_items or [])
        self.reward_fn, self.cfg, self.prompt_fn = reward_fn, cfg, prompt_fn
        self.ref = copy.deepcopy(policy).eval() if cfg.kl_coef > 0 else None
        if self.ref is not None:
            for p in self.ref.parameters():
                p.requires_grad_(False)
        self.opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.rng = random.Random(cfg.seed)
        self.gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.monitor = HackingMonitor()
        self.rollout_tokens = 0
        self.step = 0
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "metrics.jsonl").write_text("")

    # ---------------------------------------------------------------- rollouts
    @torch.no_grad()
    def sample_group(self, idx: int) -> list[Rollout]:
        item = self.items[idx]
        device = next(self.policy.parameters()).device
        p_ids = self.tok.encode(self.prompt_fn(item), add_bos=True)
        prompt = torch.tensor([p_ids] * self.cfg.group_size, device=device)
        seqs = generate(
            self.policy,
            prompt,
            self.cfg.max_new_tokens,
            temperature=self.cfg.temperature,
            eos_id=self.eos_id,
            generator=self.gen,
        )
        P = len(p_ids)
        comp = seqs[:, P:]
        is_eos = comp == self.eos_id
        first = torch.where(
            is_eos.any(1),
            is_eos.float().argmax(1),
            torch.full_like(is_eos[:, 0], comp.size(1), dtype=torch.long),
        )
        pos = torch.arange(comp.size(1), device=device).unsqueeze(0)
        mask = (pos <= first.unsqueeze(1)) & (pos < comp.size(1))
        out = []
        for g in range(self.cfg.group_size):
            n = int(mask[g].sum())
            toks = comp[g, :n].tolist()
            truncated = self.eos_id not in toks
            text = self.tok.decode([t for t in toks if t != self.eos_id])
            out.append(
                Rollout(idx, seqs[g], P, mask[g], text, truncated, self.reward_fn(text, item, truncated))
            )
            self.rollout_tokens += n
        return out

    # ---------------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self, limit: int | None = None) -> float:
        items = self.eval_items[:limit] if limit else self.eval_items
        if not items:
            return float("nan")
        self.policy.eval()
        device = next(self.policy.parameters()).device
        correct = 0
        for it in items:
            ids = torch.tensor([self.tok.encode(self.prompt_fn(it), add_bos=True)], device=device)
            s = generate(self.policy, ids, self.cfg.max_new_tokens, temperature=0.0, eos_id=self.eos_id)
            toks = s[0, ids.size(1) :].tolist()
            truncated = self.eos_id not in toks
            toks = toks[: toks.index(self.eos_id)] if not truncated else toks
            correct += self.reward_fn(self.tok.decode(toks), it, truncated).correct
        return correct / len(items)

    # ---------------------------------------------------------------- update
    def train_step(self) -> dict[str, Any]:
        cfg = self.cfg
        self.policy.eval()
        idxs = self.rng.sample(range(len(self.items)), min(cfg.prompts_per_step, len(self.items)))
        groups = [self.sample_group(i) for i in idxs]
        rewards = torch.tensor([[r.reward.reward for r in g] for g in groups])
        adv = group_advantages(rewards, cfg.advantage_mode)
        zero_var = rewards.std(dim=1) == 0
        batch: list[tuple[Rollout, float]] = []
        for gi, g in enumerate(groups):
            if cfg.skip_zero_var_groups and bool(zero_var[gi]):
                continue
            batch += [(r, float(adv[gi, k])) for k, r in enumerate(g)]
        flat = [r for g in groups for r in g]
        stats: dict[str, Any] = {
            "step": self.step + 1,
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),
            "train_acc": sum(r.reward.correct for r in flat) / len(flat),
            "frac_zero_var_groups": float(zero_var.float().mean()),
            "mean_len": sum(int(r.mask.sum()) for r in flat) / len(flat),
            "truncation_rate": sum(r.truncated for r in flat) / len(flat),
            "rollout_tokens": self.rollout_tokens,
            "n_train_seqs": len(batch),
        }
        if batch:
            stats.update(self._update(batch))
        self.step += 1
        stats["warnings"] = self.monitor.update(
            [r.reward.reward for r in flat],
            [int(r.mask.sum()) for r in flat],
            [r.text for r in flat],
            [r.reward.extracted for r in flat],
            [r.prompt_idx for r in flat],
            [r.truncated for r in flat],
            [r.reward.flags for r in flat],
            stats["frac_zero_var_groups"],
        )
        return stats

    def _update(self, batch: list[tuple[Rollout, float]]) -> dict[str, float]:
        cfg = self.cfg
        device = next(self.policy.parameters()).device
        # Pre-compute old / ref log-probs per rollout (sequences differ in prompt length).
        olds, refs = [], []
        with torch.no_grad():
            for r, _ in batch:
                seq = r.tokens.unsqueeze(0)
                olds.append(_completion_logprobs(self.policy, seq, r.prompt_len, cfg.temperature)[0])
                if self.ref is not None:
                    refs.append(_completion_logprobs(self.ref, seq, r.prompt_len, cfg.temperature)[0])
        self.policy.train()
        logs: dict[str, list[float]] = {
            "loss": [],
            "clip_frac": [],
            "approx_kl_old": [],
            "kl_ref": [],
            "entropy_proxy": [],
            "grad_norm": [],
        }
        order = list(range(len(batch)))
        for _ in range(cfg.ppo_epochs):
            self.rng.shuffle(order)
            for s in range(0, len(order), cfg.minibatch_size):
                mb = order[s : s + cfg.minibatch_size]
                self.opt.zero_grad(set_to_none=True)
                total_tokens = sum(int(batch[i][0].mask.sum()) for i in mb)
                agg = {k: 0.0 for k in ("loss", "clip_frac", "approx_kl_old", "kl_ref", "entropy_proxy")}
                for i in mb:
                    r, a = batch[i]
                    seq = r.tokens.unsqueeze(0).to(device)
                    logp = _completion_logprobs(self.policy, seq, r.prompt_len, cfg.temperature)
                    m = r.mask.unsqueeze(0).to(device)
                    out = policy_loss(
                        logp,
                        olds[i].unsqueeze(0),
                        torch.tensor([a], device=device),
                        m,
                        cfg.objective,
                        cfg.clip_low,
                        cfg.clip_high,
                        refs[i].unsqueeze(0) if refs else None,
                        cfg.kl_coef,
                        "token_mean" if cfg.loss_agg == "token_mean" else cfg.loss_agg,
                        cfg.max_new_tokens,
                    )
                    n_tok = int(r.mask.sum())
                    # token_mean over the whole minibatch: weight each sequence by its token share
                    w = n_tok / max(1, total_tokens) if cfg.loss_agg == "token_mean" else 1.0 / len(mb)
                    (out.loss * w).backward()  # type: ignore[no-untyped-call]
                    agg["loss"] += float(out.loss) * w
                    agg["clip_frac"] += out.clip_frac * w
                    agg["approx_kl_old"] += out.approx_kl_old * w
                    agg["kl_ref"] += out.kl_ref * w
                    agg["entropy_proxy"] += float(-(logp.detach() * m).sum() / m.sum().clamp_min(1)) * w
                gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip)
                self.opt.step()
                for k, v in agg.items():
                    logs[k].append(v)
                logs["grad_norm"].append(float(gn))
        return {k: sum(v) / len(v) for k, v in logs.items() if v}

    # ---------------------------------------------------------------- driver
    def fit(self) -> dict[str, Any]:
        cfg = self.cfg
        t0 = time.monotonic()
        history = []
        init_acc = self.evaluate() if self.eval_items else None
        stop = "max_steps"
        while self.step < cfg.max_steps:
            if self.rollout_tokens >= cfg.max_rollout_tokens:
                stop = "rollout_token_budget"
                break
            if time.monotonic() - t0 >= cfg.max_wall_time_s:
                stop = "wall_time_budget"
                break
            st = self.train_step()
            if self.eval_items and cfg.eval_interval and self.step % cfg.eval_interval == 0:
                st["heldout_acc"] = self.evaluate()
                if self.monitor.history:
                    self.monitor.history[-1].heldout_acc = st["heldout_acc"]
            st["elapsed_s"] = time.monotonic() - t0
            history.append(st)
            with open(self.out / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(st) + "\n")
            if cfg.save_interval and self.step % cfg.save_interval == 0:
                torch.save(
                    {"model": self.policy.state_dict(), "step": self.step, "cfg": asdict(cfg)},
                    self.out / "policy.pt",
                )
        final_acc = self.evaluate() if self.eval_items else None
        summary = {
            "stop_reason": stop,
            "steps": self.step,
            "rollout_tokens": self.rollout_tokens,
            "initial_heldout_acc": init_acc,
            "final_heldout_acc": final_acc,
            "wall_time_s": time.monotonic() - t0,
            "config": asdict(cfg),
            "warnings_total": sum(len(h["warnings"]) for h in history),
        }
        (self.out / "summary.json").write_text(
            json.dumps(
                summary,
                indent=2,
                default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x),
            )
        )
        return summary

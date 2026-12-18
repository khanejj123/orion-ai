"""Controlled CPU experiment: do inference-time strategies and RLVR improve a small ORION
model on held-out arithmetic? (Real, bounded runs; results go to experiments/<name>/.)

Stage 1  pre-train ORION (byte tokenizer) on "a+b=c" / "a-b=c" lines with the V2 Trainer.
Stage 2  evaluate on 500 held-out problems (disjoint by construction): greedy, self-consistency,
         best-of-N (mean log-prob), adaptive self-consistency, pass@k (oracle upper bound).
Stage 3  RLVR from the pre-trained checkpoint on a separate prompt pool: PG vs GRPO vs GRPO+KL,
         same budget; held-out greedy accuracy before/after with paired tests.

    python scripts/exp_arithmetic_reasoning.py --out experiments/arith_v1 --pretrain-steps 1500
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch

from orion.data.shards import write_shard
from orion.data.synthetic import make_arithmetic_problems
from orion.evaluation.metrics import mcnemar_exact, mean_pass_at_k, wilson_interval
from orion.inference.generate import generate
from orion.model import OrionConfig, OrionTransformer
from orion.reasoning.strategies import (
    Candidate,
    adaptive_self_consistency,
    best_of_n,
    greedy,
    self_consistency,
)
from orion.reinforcement.local_grpo import GRPOConfig, LocalGRPOTrainer
from orion.rewards import RewardResult
from orion.tokenizer import ByteTokenizer
from orion.training.trainer import Trainer, TrainerConfig

TOK = ByteTokenizer()


def canon(a: str | None) -> str | None:
    if a is None:
        return None
    a = a.strip()
    try:
        return str(int(a))
    except ValueError:
        return None


class OrionSampler:
    def __init__(self, model: OrionTransformer, max_new: int = 6, seed: int = 0) -> None:
        self.model, self.max_new = model, max_new
        self.gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def __call__(self, prompt: str, n: int, temperature: float) -> list[Candidate]:
        self.model.eval()
        ids = torch.tensor([TOK.encode(prompt, add_bos=True)] * n)
        seqs = generate(
            self.model, ids, self.max_new, temperature=temperature, eos_id=TOK.EOS, generator=self.gen
        )
        logits, _ = self.model(seqs[:, :-1])
        lp = torch.log_softmax(
            logits.float() / max(temperature, 1e-6) if temperature > 0 else logits.float(), -1
        )
        tok_lp = lp.gather(-1, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)[:, ids.size(1) - 1 :]
        out = []
        for i, s in enumerate(seqs[:, ids.size(1) :].tolist()):
            n_tok = s.index(TOK.EOS) + 1 if TOK.EOS in s else len(s)
            out.append(Candidate(TOK.decode(s[:n_tok]), n_tok, float(tok_lp[i, :n_tok].sum())))
        return out


def split_line(line: str) -> tuple[str, str]:
    q, a = line.split("=")
    return q + "=", a


def evaluate_strategies(model: OrionTransformer, test: list[str], k: int, seed: int) -> dict[str, Any]:
    sampler = OrionSampler(model, seed=seed)
    res: dict[str, Any] = {}
    correct: dict[str, list[bool]] = {s: [] for s in ("greedy", f"sc@{k}", f"bon@{k}_logprob", "adaptive_sc")}
    cost: dict[str, int] = {s: 0 for s in correct}
    pass_rows = []
    for line in test:
        prompt, gold = split_line(line)
        decisions = {
            "greedy": greedy(sampler, prompt, canon),
            f"sc@{k}": self_consistency(sampler, prompt, canon, n=k, temperature=0.8),
            f"bon@{k}_logprob": best_of_n(
                sampler, prompt, canon, lambda c: c.mean_logprob, n=k, temperature=0.8
            ),
            "adaptive_sc": adaptive_self_consistency(
                sampler, prompt, canon, max_samples=k, batch=2, temperature=0.8
            ),
        }
        for name, d in decisions.items():
            correct[name].append(d.answer == gold)
            cost[name] += d.n_samples
        pass_rows.append([canon(c.text) == gold for c in decisions[f"sc@{k}"].candidates])
    n = len(test)
    for name, c in correct.items():
        s = sum(c)
        res[name] = {
            "acc": s / n,
            "ci95": wilson_interval(s, n),
            "samples_per_q": cost[name] / n,
            "vs_greedy_mcnemar": mcnemar_exact(correct["greedy"], c) if name != "greedy" else None,
        }
    res[f"pass@{k}_oracle_upper_bound"] = mean_pass_at_k(pass_rows, k)
    res["pass@1_sampled_t0.8"] = mean_pass_at_k(pass_rows, 1)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="experiments/arith_v1")
    p.add_argument("--pretrain-steps", type=int, default=1500)
    p.add_argument("--rl-steps", type=int, default=40)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # ---- data: unique problems, disjoint train / RL-pool / test
    lines = make_arithmetic_problems(20_000, max_operand=99, seed=args.seed, ops=("+", "-"))
    test, rl_pool, train = (
        lines[: args.n_test],
        lines[args.n_test : args.n_test + 2000],
        lines[args.n_test + 2000 :],
    )
    assert not (set(test) & set(train)) and not (set(test) & set(rl_pool))
    ids = [t for line in train for t in TOK.encode(line, add_eos=True)]
    write_shard(out / "data" / "train", ids, TOK.EOS, 260)
    val_ids = [t for line in rl_pool[:500] for t in TOK.encode(line, add_eos=True)]
    write_shard(out / "data" / "val", val_ids, TOK.EOS, 260)

    mcfg = OrionConfig(vocab_size=260, max_seq_len=64, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2)
    tcfg = TrainerConfig(
        train_shards=[str(out / "data" / "train.bin")],
        val_shards=[str(out / "data" / "val.bin")],
        out_dir=str(out / "pretrain"),
        device="cpu",
        micro_batch_size=32,
        grad_accum_steps=1,
        seq_len=64,
        max_steps=args.pretrain_steps,
        warmup_steps=100,
        lr=2e-3,
        min_lr=1e-4,
        eval_interval=250,
        eval_batches=10,
        save_interval=500,
        log_interval=100,
        seed=args.seed,
        resume=False,
    )
    t0 = time.time()
    trainer = Trainer(mcfg, tcfg)
    pre = trainer.fit()
    model = trainer.raw_model.eval()
    report: dict[str, Any] = {
        "pretrain": {k: v for k, v in pre.items() if k != "hardware"},
        "params": model.num_parameters(),
        "pretrain_wall_s": time.time() - t0,
    }
    print("pretrain", json.dumps(report["pretrain"], default=str), flush=True)

    # ---- inference-time strategies on held-out test
    t0 = time.time()
    report["strategies"] = evaluate_strategies(model, test, args.k, args.seed)
    report["strategies_wall_s"] = time.time() - t0
    print("strategies", json.dumps(report["strategies"], default=str), flush=True)

    # ---- RLVR variants from the same checkpoint, equal budgets
    def reward(text: str, item: dict[str, Any], truncated: bool) -> RewardResult:
        pred = canon(text)
        ok = pred == item["answer"]
        return RewardResult(float(ok), ok, pred is not None, pred, [] if pred is not None else ["no_answer"])

    rl_items = [{"prompt": split_line(x)[0], "answer": split_line(x)[1]} for x in rl_pool]
    test_items = [{"prompt": split_line(x)[0], "answer": split_line(x)[1]} for x in test]
    base_correct = []
    sampler = OrionSampler(model)
    for it in test_items:
        base_correct.append(greedy(sampler, it["prompt"], canon).answer == it["answer"])
    report["rl"] = {"baseline_greedy_acc": sum(base_correct) / len(base_correct)}
    variants = {
        "pg (simplified, 1 epoch, no clip)": dict(objective="pg", ppo_epochs=1, kl_coef=0.0),
        "grpo (clip 0.2/0.28, 2 epochs)": dict(objective="grpo", ppo_epochs=2, kl_coef=0.0),
        "grpo + kl 0.05": dict(objective="grpo", ppo_epochs=2, kl_coef=0.05),
    }
    for name, kw in variants.items():
        torch.manual_seed(args.seed)
        policy = copy.deepcopy(model)
        cfg = GRPOConfig(
            group_size=8,
            prompts_per_step=16,
            max_new_tokens=6,
            temperature=1.0,
            lr=2e-5,
            minibatch_size=64,
            max_steps=args.rl_steps,
            eval_interval=0,
            seed=args.seed,
            out_dir=str(out / "rl" / (name.split()[0] + ("_kl" if kw["kl_coef"] else ""))),
            **kw,
        )  # type: ignore[arg-type]
        t0 = time.time()
        tr = LocalGRPOTrainer(policy, TOK, TOK.EOS, rl_items, reward, cfg)
        s = tr.fit()
        sampler = OrionSampler(policy)
        after = [greedy(sampler, it["prompt"], canon).answer == it["answer"] for it in test_items]
        report["rl"][name] = {
            "heldout_greedy_acc": sum(after) / len(after),
            "ci95": wilson_interval(sum(after), len(after)),
            "mcnemar_vs_base": mcnemar_exact(base_correct, after),
            "rollout_tokens": s["rollout_tokens"],
            "wall_s": time.time() - t0,
            "warnings_total": s["warnings_total"],
        }
        print(name, json.dumps(report["rl"][name], default=str), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()

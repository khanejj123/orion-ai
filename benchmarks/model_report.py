"""Report parameter counts, KV-cache memory and CPU train-step throughput per config.

Usage:
    python benchmarks/model_report.py [--throughput] [--seq-len 256] [--batch-size 8]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from orion.model.config import OrionConfig
from orion.model.transformer import OrionTransformer

ROOT = Path(__file__).resolve().parents[1]


def train_step_tokens_per_s(model: OrionTransformer, batch: int, seq: int, steps: int = 5) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    idx = torch.randint(0, model.cfg.vocab_size, (batch, seq + 1))
    x, y = idx[:, :-1], idx[:, 1:]
    for i in range(steps + 1):
        if i == 1:  # first step is warm-up
            t0 = time.perf_counter()
        _, loss = model(x, y)
        assert loss is not None
        opt.zero_grad()
        loss.backward()
        opt.step()
    return steps * batch * seq / (time.perf_counter() - t0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--throughput", action="store_true")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    torch.manual_seed(0)
    header = (
        "| config | d_model | layers | heads (q/kv) | params | non-emb params "
        "| KV cache fp16 @ max_seq_len, B=1 |"
    )
    if args.throughput:
        header += f" CPU train tok/s (B={args.batch_size}, T={args.seq_len}) |"
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for f in sorted((ROOT / "configs" / "model").glob("*.yaml")):
        cfg = OrionConfig.from_yaml(f)
        model = OrionTransformer(cfg)
        kv = model.new_kv_cache(1, dtype=torch.float16).nbytes() / 2**20
        row = (
            f"| {f.stem} | {cfg.d_model} | {cfg.n_layers} | {cfg.n_heads}/{cfg.n_kv_heads} | "
            f"{model.num_parameters() / 1e6:.2f}M | {model.num_parameters(True) / 1e6:.2f}M | "
            f"{kv:.2f} MiB (ctx {cfg.max_seq_len}) |"
        )
        if args.throughput:
            seq = min(args.seq_len, cfg.max_seq_len)
            row += f" {train_step_tokens_per_s(model, args.batch_size, seq):,.0f} |"
        print(row)


if __name__ == "__main__":
    main()

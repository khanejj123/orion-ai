"""CPU smoke training: tiny ORION model on a synthetic arithmetic corpus.

Purpose: validate the *pipeline* end-to-end (data -> model -> loss -> backward ->
optimiser -> eval -> checkpoint -> generation), not to produce a useful model.

Usage:
    python -m orion.training.smoke --config configs/train/smoke_cpu.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from orion.data.synthetic import TokenStream, make_arithmetic_problems, split_problems
from orion.inference.generate import generate
from orion.model.config import OrionConfig
from orion.model.transformer import OrionTransformer
from orion.tokenizer.byte_tokenizer import ByteTokenizer
from orion.training.config import TrainConfig, load_run_config
from orion.training.schedule import cosine_with_warmup
from orion.training.utils import build_optimizer, resolve_device, set_seed


def build_streams(tok: ByteTokenizer, tcfg: TrainConfig) -> tuple[TokenStream, TokenStream]:
    lines = make_arithmetic_problems(tcfg.n_problems, seed=tcfg.seed)
    train_lines, val_lines = split_problems(lines, tcfg.val_fraction)
    assert not set(train_lines) & set(val_lines), "train/val leakage"

    def to_ids(ls: list[str]) -> list[int]:
        ids: list[int] = []
        for line in ls:
            ids.extend(tok.encode(line, add_bos=True, add_eos=True))
        return ids

    return TokenStream(to_ids(train_lines), tcfg.seq_len), TokenStream(to_ids(val_lines), tcfg.seq_len)


@torch.no_grad()
def evaluate(model: OrionTransformer, stream: TokenStream, tcfg: TrainConfig, device: torch.device) -> float:
    model.eval()
    g = torch.Generator().manual_seed(0)  # fixed eval windows across evaluations
    losses = []
    for _ in range(tcfg.eval_batches):
        x, y = stream.get_batch(tcfg.batch_size, g)
        _, loss = model(x.to(device), y.to(device))
        assert loss is not None
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run(model_cfg: OrionConfig, tcfg: TrainConfig) -> dict[str, float | int | str]:
    set_seed(tcfg.seed)
    device = resolve_device(tcfg.device)
    tok = ByteTokenizer()
    if model_cfg.vocab_size < tok.vocab_size:
        raise ValueError("model vocab_size smaller than tokenizer vocab")
    if tcfg.seq_len > model_cfg.max_seq_len:
        raise ValueError("train seq_len exceeds model max_seq_len")

    train_stream, val_stream = build_streams(tok, tcfg)
    model = OrionTransformer(model_cfg).to(device)
    opt = build_optimizer(model, tcfg.lr, tcfg.weight_decay, (tcfg.beta1, tcfg.beta2))
    out_dir = Path(tcfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    n_params = model.num_parameters()
    print(
        f"[orion] device={device} params={n_params:,} "
        f"train_tokens={len(train_stream):,} val_tokens={len(val_stream):,}"
    )

    def log(rec: dict[str, float | int]) -> None:
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    g = torch.Generator().manual_seed(tcfg.seed)
    init_val = evaluate(model, val_stream, tcfg, device)
    print(f"[orion] step 0 val_loss={init_val:.4f} (ln V = {math.log(model_cfg.vocab_size):.4f})")
    log({"step": 0, "val_loss": init_val})

    model.train()
    t0 = time.perf_counter()
    tokens_seen = 0
    train_loss = float("nan")
    val_loss = init_val
    for step in range(1, tcfg.max_steps + 1):
        lr = cosine_with_warmup(step - 1, tcfg.lr, tcfg.min_lr, tcfg.warmup_steps, tcfg.max_steps)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = train_stream.get_batch(tcfg.batch_size, g)
        _, loss = model(x.to(device), y.to(device))
        assert loss is not None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()
        tokens_seen += x.numel()
        train_loss = loss.item()
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        if step % tcfg.log_interval == 0:
            elapsed = time.perf_counter() - t0
            rec = {
                "step": step,
                "train_loss": train_loss,
                "lr": lr,
                "grad_norm": float(grad_norm),
                "tokens_per_s": tokens_seen / elapsed,
            }
            log(rec)
            print(
                f"[orion] step {step} loss={train_loss:.4f} lr={lr:.2e} "
                f"gnorm={float(grad_norm):.3f} tok/s={tokens_seen / elapsed:,.0f}"
            )
        if step % tcfg.eval_interval == 0 or step == tcfg.max_steps:
            val_loss = evaluate(model, val_stream, tcfg, device)
            log({"step": step, "val_loss": val_loss})
            print(f"[orion] step {step} val_loss={val_loss:.4f} ppl={math.exp(val_loss):.3f}")
    wall = time.perf_counter() - t0

    torch.save(
        {"model": model.state_dict(), "model_config": model_cfg.to_dict(), "train_config": tcfg.to_dict()},
        out_dir / "checkpoint.pt",
    )

    prompt = torch.tensor([tok.encode("12+7=", add_bos=True)], device=device)
    sample = generate(model, prompt, max_new_tokens=8, temperature=0.0, eos_id=tok.EOS)
    completion = tok.decode(sample[0].tolist())

    summary: dict[str, float | int | str] = {
        "params": n_params,
        "steps": tcfg.max_steps,
        "tokens_seen": tokens_seen,
        "initial_val_loss": init_val,
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
        "final_val_ppl": math.exp(val_loss),
        "wall_time_s": wall,
        "tokens_per_s": tokens_seen / wall,
        "device": str(device),
        "torch_version": torch.__version__,
        "greedy_sample_12+7=": completion,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[orion] done: {json.dumps(summary)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/smoke_cpu.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    model_cfg, tcfg = load_run_config(args.config)
    if args.max_steps is not None:
        tcfg.max_steps = args.max_steps
    if args.out_dir is not None:
        tcfg.out_dir = args.out_dir
    run(model_cfg, tcfg)


if __name__ == "__main__":
    main()

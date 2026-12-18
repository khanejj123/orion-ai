"""Benchmark ORION V2 training-step variants against the original notebook-01 model.

Same architecture size as notebook 01 (vocab 8192, d=384, 6 layers, 6/2 heads, FFN 1024,
context 256). Measures forward+backward+AdamW step throughput and peak memory.

    python benchmarks/bench_training.py --device cuda --batch-size 32 --steps 20
    python benchmarks/bench_training.py --device cpu --batch-size 8 --steps 5

Results are printed as a Markdown table and saved as JSON. Run it on the target GPU before
choosing settings for long jobs; CPU numbers do not transfer to GPUs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from original_nb01 import Config as OrigConfig  # noqa: E402
from original_nb01 import Orion as OrigModel  # noqa: E402

from orion.model import OrionConfig, OrionTransformer  # noqa: E402
from orion.optimization import autocast_dtype, detect_hardware, select_precision  # noqa: E402


def orion_cfg(**kw: object) -> OrionConfig:
    return OrionConfig(
        vocab_size=8192,
        max_seq_len=256,
        d_model=384,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        ffn_hidden=1024,
        **kw,  # type: ignore[arg-type]
    )


def bench(
    make: Callable[[], torch.nn.Module],
    device: torch.device,
    batch: int,
    seq: int,
    steps: int,
    precision: str,
    compile_model: bool = False,
) -> dict[str, float]:
    torch.manual_seed(0)
    model = make().to(device)
    if compile_model:
        model = torch.compile(model)  # type: ignore[assignment]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    dtype = autocast_dtype(precision)
    idx = torch.randint(0, 8192, (batch, seq + 1), device=device)
    x, y = idx[:, :-1], idx[:, 1:]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(steps + 2):  # 2 warm-up steps (compile, allocator)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        ctx = torch.autocast(device.type, dtype=dtype) if dtype else contextlib.nullcontext()
        with ctx:
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if i >= 2:
            times.append(time.perf_counter() - t0)
    times.sort()
    median = times[len(times) // 2]
    out = {"tokens_per_s": batch * seq / median, "step_ms": median * 1e3}
    if device.type == "cuda":
        out["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--precision", default="auto")
    p.add_argument("--compile", action="store_true", help="also benchmark torch.compile variants")
    p.add_argument("--out", default="experiments/bench_training.json")
    args = p.parse_args()
    hw = detect_hardware(args.device)
    device = torch.device(hw.device)
    precision = select_precision(hw, args.precision)
    variants: dict[str, tuple[Callable[[], torch.nn.Module], bool]] = {
        "original_nb01": (lambda: OrigModel(OrigConfig()), False),
        "orion_v2 (repeat-kv GQA)": (lambda: OrionTransformer(orion_cfg()), False),
        "orion_v2 (native SDPA GQA)": (lambda: OrionTransformer(orion_cfg(gqa_impl="native")), False),
        "orion_v2 + grad checkpointing": (
            lambda: OrionTransformer(orion_cfg(gradient_checkpointing=True)),
            False,
        ),
    }
    if args.compile:
        variants["original_nb01 + compile"] = (lambda: OrigModel(OrigConfig()), True)
        variants["orion_v2 + compile"] = (lambda: OrionTransformer(orion_cfg()), True)
    results = {}
    for name, (make, comp) in variants.items():
        results[name] = bench(make, device, args.batch_size, args.seq_len, args.steps, precision, comp)
        print(name, results[name], flush=True)
    base = results["original_nb01"]["tokens_per_s"]
    print(
        f"\nDevice: {hw.name} | precision: {precision} | torch {torch.__version__} | "
        f"B={args.batch_size} T={args.seq_len} | SDPA backends: {hw.sdpa_backends}\n"
    )
    print("| variant | tokens/s | step (ms) | speed-up vs original | peak mem (GB) |")
    print("|---|---|---|---|---|")
    for name, r in results.items():
        mem = f"{r['peak_mem_gb']:.2f}" if "peak_mem_gb" in r else "n/a (CPU)"
        print(
            f"| {name} | {r['tokens_per_s']:,.0f} | {r['step_ms']:.1f} | "
            f"{r['tokens_per_s'] / base:.2f}x | {mem} |"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {
                "hardware": hw.to_dict(),
                "precision": precision,
                "batch": args.batch_size,
                "seq": args.seq_len,
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

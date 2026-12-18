# Optimised training framework (V2)

Entry point: `python -m orion.training.trainer --config <yaml>` (or `orion-train`).
Multi-GPU: `torchrun --standalone --nproc_per_node=N -m orion.training.trainer --config <yaml>`.

## Features and how they behave on Kaggle / Colab / cloud

| Feature | Implementation | Hardware behaviour |
|---|---|---|
| Precision auto-detection | `orion.optimization.detect_hardware` + `select_precision` | bf16 only on compute capability ≥ 8.0 (A100, L4, A10, H100). T4 (7.5) and P100 (6.0) → fp16 + `GradScaler`. CPU → fp32. Explicit `bf16` on a T4 raises instead of silently emulating. |
| Attention kernels | PyTorch SDPA; backends probed at start-up and logged | FlashAttention-2 kernel needs sm80+ and fp16/bf16 without an explicit mask. On T4 the memory-efficient kernel is used. Never assumed. |
| TF32 | enabled on Ampere+ | free speed-up for fp32 parts |
| Gradient accumulation | `grad_accum_steps` per rank; DDP `no_sync()` on all but the last micro-step | one all-reduce per optimizer step |
| DDP | torchrun env vars; NCCL on GPU, gloo on CPU | tested with 2 CPU processes: parameters identical across ranks after training |
| Sequence packing | memory-mapped token shards, EOS-separated documents; optional block-diagonal mask (`packing_mask`) | mask disables Flash kernels — measure both |
| Dynamic batching (SFT/eval) | `orion.data.batching.token_budget_batches`, `pack_examples` (first-fit decreasing) | higher padding efficiency (tested) |
| Efficient data loading | `np.memmap` shards (uint16 for vocab ≤ 65 536), pinned memory, non-blocking copies | no Python dataset objects in RAM |
| Deterministic, resumable sampling | window positions = f(seed, step, micro, rank) | resume reproduces the exact batches |
| Automatic checkpoint recovery | atomic writes (`tmp` + `fsync` + rename), `latest.json`, newest-valid fallback, keep-last-N + best | resumed run is **bit-identical** to an uninterrupted one on CPU (tested); a truncated checkpoint is skipped (tested) |
| Time budget / preemption | `max_hours`, SIGTERM/SIGINT handler → save at the next step boundary; all ranks agree to stop | Kaggle/Colab session limits |
| Gradient checkpointing | `gradient_checkpointing: true` | ~less activation memory, ~20–35% slower |
| `torch.compile` | `compile: true` | measure compile time vs run length |
| Monitoring | tokens/s, step time, ETA, MFU (vs datasheet peak), CUDA memory (allocated/peak/reserved), loss scale, grad norm | JSONL by default; MLflow or W&B optional (`tracker:`) |
| Profiling | `profile: true` → `torch.profiler` trace for `profile_steps` in `out_dir/profiler` (TensorBoard) | |
| Curriculum mixtures | `mixture:` (sources → shards, stages with weights) | see `docs/DATA_PIPELINE.md` |

## Benchmark against the original notebook-01 model

`python benchmarks/bench_training.py --device cuda --batch-size 32 --steps 20 [--compile]`
runs the **verbatim** notebook-01 model (`benchmarks/original_nb01.py`) and ORION V2
variants at the same size (vocab 8192, d 384, 6 layers, 6/2 heads, FFN 1024, ctx 256).
Only CPU numbers exist so far (see PROJECT_STATE.md, E5). GPU numbers must be measured on
the target GPU before choosing settings; CPU speed-ups do not transfer.

## Throughput estimation before a long run

1. Run 30–50 steps with the real config (`--max-steps 50`) and read `tokens_per_s`, `eta_h`,
   `mem_peak_gb` from the logs.
2. Total time ≈ `max_steps × tokens_per_step / tokens_per_s`. Compare with the session limit
   and the token budget (≈ 20 tokens/parameter for compute-optimal pre-training).
3. If memory is the limit: lower `micro_batch_size` and raise `grad_accum_steps` (same
   tokens/step), then enable `gradient_checkpointing`.

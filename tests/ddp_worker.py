"""Executed by test_trainer.py under torchrun (2 CPU processes, gloo backend)."""

import sys

import torch
import torch.distributed as dist

from orion.model import OrionConfig
from orion.training.trainer import Trainer, TrainerConfig

train, val, out = sys.argv[1:4]
model = OrionConfig(vocab_size=260, max_seq_len=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2)
cfg = TrainerConfig(
    train_shards=[train],
    val_shards=[val],
    out_dir=out,
    device="cpu",
    micro_batch_size=4,
    grad_accum_steps=2,
    seq_len=32,
    max_steps=6,
    warmup_steps=2,
    eval_interval=3,
    eval_batches=2,
    save_interval=3,
    log_interval=2,
    resume=False,
)
trainer = Trainer(model, cfg)
# Patch destroy so we can still compare parameters across ranks after fit().
destroy = dist.destroy_process_group
dist.destroy_process_group = lambda *a, **k: None  # type: ignore[assignment]
summary = trainer.fit()
vec = torch.cat([p.detach().flatten() for p in trainer.raw_model.parameters()])
gathered = [torch.zeros_like(vec) for _ in range(dist.get_world_size())]
dist.all_gather(gathered, vec)
assert all(torch.equal(gathered[0], g) for g in gathered), "ranks diverged"
assert summary["steps"] == 6
if dist.get_rank() == 0:
    print("DDP_OK", summary["tokens_seen"])
destroy()

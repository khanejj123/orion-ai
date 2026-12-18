"""Optimised pre-training loop: AMP (bf16/fp16 auto), gradient accumulation, DDP,
gradient checkpointing, torch.compile, packing, profiling, throughput/MFU monitoring,
time budget and automatic checkpoint recovery.

Single GPU / CPU:
    python -m orion.training.trainer --config configs/train/pretrain_v2_20m_t4.yaml
Multi-GPU (one node):
    torchrun --standalone --nproc_per_node=2 -m orion.training.trainer --config ...
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import signal
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from orion.data.curriculum import MixtureSchedule, MixtureShardDataset
from orion.data.shards import Batch, TokenShardDataset
from orion.model.config import OrionConfig
from orion.model.transformer import OrionTransformer
from orion.optimization.hardware import (
    autocast_dtype,
    configure_backends,
    detect_hardware,
    peak_tflops,
    select_precision,
)
from orion.training.checkpoint import CheckpointManager, rng_state, set_rng_state
from orion.training.monitor import JsonlTracker, ThroughputMonitor, Tracker, memory_stats
from orion.training.schedule import cosine_with_warmup
from orion.training.utils import build_optimizer, set_seed


@dataclass
class TrainerConfig:
    train_shards: list[str] = field(default_factory=list)
    val_shards: list[str] = field(default_factory=list)
    out_dir: str = "experiments/run"
    seed: int = 1337
    device: str = "auto"
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    micro_batch_size: int = 8
    grad_accum_steps: int = 4  # per rank
    seq_len: int = 512
    max_steps: int = 1000
    warmup_steps: int = 100
    lr: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    packing_mask: bool = False  # block-diagonal doc mask (disables FlashAttention kernels)
    gradient_checkpointing: bool = False
    compile: bool = False
    eval_interval: int = 200
    eval_batches: int = 20
    save_interval: int = 200
    keep_last: int = 3
    log_interval: int = 10
    max_hours: float | None = None
    resume: bool = True
    profile: bool = False
    profile_steps: tuple[int, int] = (5, 10)
    mixture: dict[str, Any] | None = None  # {"sources": {name: [shards]}, "stages": [...]}
    tracker: str = "jsonl"  # jsonl | mlflow | wandb
    run_name: str = "orion"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainerConfig:
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"Unknown trainer keys: {sorted(bad)}")
        if "profile_steps" in d:
            d = {**d, "profile_steps": tuple(d["profile_steps"])}
        return cls(**d)


@dataclass
class DistInfo:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1


def setup_distributed(device_type: str) -> DistInfo:
    """Initialise torch.distributed from torchrun's environment variables (if present)."""
    if "RANK" not in os.environ or int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return DistInfo()
    info = DistInfo(int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"]))
    backend = "nccl" if device_type == "cuda" else "gloo"
    if device_type == "cuda":
        torch.cuda.set_device(info.local_rank)
    dist.init_process_group(backend=backend)
    return info


class Trainer:
    def __init__(self, model_cfg: OrionConfig, cfg: TrainerConfig) -> None:
        self.cfg = cfg
        hw = detect_hardware(cfg.device)
        self.dist = setup_distributed(hw.device)
        self.device = torch.device(f"cuda:{self.dist.local_rank}" if hw.device == "cuda" else hw.device)
        self.hw = hw
        configure_backends(hw)
        self.precision = select_precision(hw, cfg.precision)
        self.amp_dtype = autocast_dtype(self.precision)
        set_seed(cfg.seed + self.dist.rank, deterministic=False)

        if cfg.gradient_checkpointing:
            model_cfg = OrionConfig.from_dict({**model_cfg.to_dict(), "gradient_checkpointing": True})
        self.model_cfg = model_cfg
        self.raw_model = OrionTransformer(model_cfg).to(self.device)
        self.optimizer = build_optimizer(self.raw_model, cfg.lr, cfg.weight_decay, (cfg.beta1, cfg.beta2))
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.precision == "fp16")
        self.ckpt = CheckpointManager(cfg.out_dir, cfg.keep_last)
        self.step = 0
        self.best_val = math.inf
        self.tokens_seen = 0
        if cfg.resume:
            self._try_resume()

        model: torch.nn.Module = self.raw_model
        if cfg.compile:
            model = torch.compile(model)  # type: ignore[assignment]
        if self.dist.enabled:
            model = DDP(model, device_ids=[self.dist.local_rank] if self.device.type == "cuda" else None)
        self.model = model

        self.train_data: TokenShardDataset | MixtureShardDataset
        if cfg.mixture:
            schedule = MixtureSchedule.from_dict(cfg.mixture)
            self.train_data = MixtureShardDataset(
                cfg.mixture["sources"], cfg.seq_len, schedule, cfg.max_steps
            )
        else:
            self.train_data = TokenShardDataset(cfg.train_shards, cfg.seq_len, cfg.packing_mask)
        self.val_data = TokenShardDataset(cfg.val_shards, cfg.seq_len) if cfg.val_shards else None
        self.tokens_per_step = (
            cfg.micro_batch_size * cfg.seq_len * cfg.grad_accum_steps * self.dist.world_size
        )
        self.monitor = ThroughputMonitor(
            self.raw_model.flops_per_token(cfg.seq_len), peak_tflops(hw), self.dist.world_size
        )
        self.tracker: Tracker | None = self._make_tracker() if self.dist.is_main else None
        self._stop_requested = False

    # ------------------------------------------------------------------ setup helpers
    def _make_tracker(self) -> Tracker:
        params = {**asdict(self.cfg), **{f"model.{k}": v for k, v in self.model_cfg.to_dict().items()}}
        if self.cfg.tracker == "mlflow":
            from orion.training.monitor import MlflowTracker

            return MlflowTracker("orion", self.cfg.run_name, params)
        if self.cfg.tracker == "wandb":
            from orion.training.monitor import WandbTracker

            return WandbTracker("orion", self.cfg.run_name, params)
        return JsonlTracker(Path(self.cfg.out_dir) / "metrics.jsonl")

    def _try_resume(self) -> None:
        state = self.ckpt.load_latest(map_location="cpu")
        if state is None:
            return
        if state["model_config"] != self.model_cfg.to_dict():
            raise ValueError("Checkpoint model config differs from the current config")
        self.raw_model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.best_val = state.get("best_val", math.inf)
        self.tokens_seen = state.get("tokens_seen", 0)
        set_rng_state(state["rng"])
        self._log_main(f"[orion] resumed from step {self.step}")

    def _state(self) -> dict[str, Any]:
        return {
            "model": self.raw_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "model_config": self.model_cfg.to_dict(),
            "trainer_config": asdict(self.cfg),
            "best_val": self.best_val,
            "tokens_seen": self.tokens_seen,
            "rng": rng_state(),
        }

    def _log_main(self, msg: str) -> None:
        if self.dist.is_main:
            print(msg, flush=True)

    def _autocast(self) -> contextlib.AbstractContextManager[Any]:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    # ------------------------------------------------------------------ core
    def _forward_loss(self, batch: Batch) -> torch.Tensor:
        with self._autocast():
            _, loss = self.model(batch.x, batch.y, position_ids=batch.position_ids, doc_ids=batch.doc_ids)
        assert loss is not None
        return loss

    @torch.no_grad()
    def evaluate(self) -> float | None:
        if self.val_data is None:
            return None
        self.model.eval()
        total = torch.zeros(2, device=self.device)
        for i, batch in enumerate(self.val_data.sequential_batches(self.cfg.micro_batch_size, None)):
            if i >= self.cfg.eval_batches * self.dist.world_size:
                break
            if i % self.dist.world_size != self.dist.rank:
                continue
            batch = batch.to(self.device)
            with self._autocast():
                _, loss = self.raw_model(batch.x, batch.y)
            assert loss is not None
            n = batch.y.numel()
            total += torch.tensor([loss.float().item() * n, n], device=self.device)
        if self.dist.enabled:
            dist.all_reduce(total)
        self.model.train()
        return float(total[0] / total[1].clamp_min(1))

    def train_step(self) -> dict[str, float]:
        cfg = self.cfg
        lr = cosine_with_warmup(self.step, cfg.lr, cfg.min_lr, cfg.warmup_steps, cfg.max_steps)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=self.device)
        for micro in range(cfg.grad_accum_steps):
            batch = self.train_data.batch(cfg.micro_batch_size, cfg.seed, self.step, micro, self.dist.rank)
            batch = batch.to(self.device)
            last = micro == cfg.grad_accum_steps - 1
            # Skip DDP gradient all-reduce on all but the last micro-step.
            sync_ctx = (
                cast(DDP, self.model).no_sync()
                if (self.dist.enabled and not last)
                else contextlib.nullcontext()
            )
            with sync_ctx:
                loss = self._forward_loss(batch) / cfg.grad_accum_steps
                self.scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            loss_acc += loss.detach()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), cfg.grad_clip)
        self.scaler.step(self.optimizer)  # skipped automatically on inf/nan grads (fp16)
        self.scaler.update()
        self.step += 1
        self.tokens_seen += self.tokens_per_step
        self.monitor.step(self.tokens_per_step)
        if self.dist.enabled:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
        return {"train_loss": float(loss_acc), "lr": lr, "grad_norm": float(grad_norm)}

    def _install_signal_handlers(self) -> None:
        def handler(signum: int, frame: Any) -> None:
            self._stop_requested = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError):  # not in main thread
                signal.signal(sig, handler)

    def _profiler(self) -> contextlib.AbstractContextManager[Any]:
        if not self.cfg.profile or not self.dist.is_main:
            return contextlib.nullcontext()
        from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

        start, end = self.cfg.profile_steps
        activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.device.type == "cuda" else [])
        return profile(
            activities=activities,
            schedule=schedule(wait=max(0, start - 1), warmup=1, active=end - start, repeat=1),
            on_trace_ready=tensorboard_trace_handler(str(Path(self.cfg.out_dir) / "profiler")),
            record_shapes=True,
            profile_memory=True,
        )

    def fit(self) -> dict[str, Any]:
        cfg = self.cfg
        self._install_signal_handlers()
        self.model.train()
        t_start = time.monotonic()
        n_params = self.raw_model.num_parameters()
        self._log_main(
            f"[orion] device={self.device} gpu={self.hw.name} precision={self.precision} "
            f"sdpa={self.hw.sdpa_backends} world={self.dist.world_size} params={n_params:,} "
            f"tokens/step={self.tokens_per_step:,} start_step={self.step}"
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        stop_reason = "max_steps"
        last_val: float | None = None
        with self._profiler() as prof:
            while self.step < cfg.max_steps:
                metrics = self.train_step()
                if prof is not None:
                    prof.step()
                if not math.isfinite(metrics["train_loss"]):
                    stop_reason = "non_finite_loss"
                    break
                if self.step % cfg.log_interval == 0 and self.tracker is not None:
                    row = {
                        **metrics,
                        **self.monitor.stats(cfg.max_steps - self.step),
                        **memory_stats(self.device),
                        "tokens_seen": self.tokens_seen,
                        "loss_scale": self.scaler.get_scale() if self.scaler.is_enabled() else 1.0,
                    }
                    self.tracker.log(row, self.step)
                    self._log_main(
                        f"[orion] step {self.step} " + " ".join(f"{k}={v:.4g}" for k, v in row.items())
                    )
                is_best = False
                if self.step % cfg.eval_interval == 0 or self.step == cfg.max_steps:
                    last_val = self.evaluate()
                    if last_val is not None:
                        is_best = last_val < self.best_val
                        self.best_val = min(self.best_val, last_val)
                        if self.tracker is not None:
                            self.tracker.log({"val_loss": last_val, "val_ppl": math.exp(last_val)}, self.step)
                        self._log_main(f"[orion] step {self.step} val_loss={last_val:.4f}")
                over_time = cfg.max_hours is not None and (time.monotonic() - t_start) > cfg.max_hours * 3600
                stop = self._stop_requested or over_time
                if self.dist.enabled:  # every rank must agree to stop at the same step
                    flag = torch.tensor([float(stop)], device=self.device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    stop = bool(flag.item())
                if self.dist.is_main and (self.step % cfg.save_interval == 0 or stop or is_best):
                    self.ckpt.save(self.step, self._state(), is_best=is_best)
                if stop:
                    stop_reason = "time_budget" if over_time else "signal"
                    break
        if self.dist.is_main:
            self.ckpt.save(self.step, self._state())
        summary = {
            "stop_reason": stop_reason,
            "steps": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val if math.isfinite(self.best_val) else None,
            "last_val_loss": last_val,
            "wall_time_h": (time.monotonic() - t_start) / 3600,
            "precision": self.precision,
            "hardware": self.hw.to_dict(),
            **self.monitor.stats(),
            **memory_stats(self.device),
        }
        if self.tracker is not None:
            self.tracker.close()
        if self.dist.enabled:
            dist.barrier()
            dist.destroy_process_group()
        return summary


def load_config(path: str | Path) -> tuple[OrionConfig, TrainerConfig]:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "model_config" in raw:
        mc = OrionConfig.from_yaml(path.parent / raw["model_config"])
        if raw.get("model"):
            mc = OrionConfig.from_dict({**mc.to_dict(), **raw["model"]})
    else:
        mc = OrionConfig.from_dict(raw["model"])
    return mc, TrainerConfig.from_dict(raw.get("trainer", {}))


def main() -> None:
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--out-dir")
    args = p.parse_args()
    mc, tc = load_config(args.config)
    if args.max_steps is not None:
        tc.max_steps = args.max_steps
    if args.out_dir is not None:
        tc.out_dir = args.out_dir
    summary = Trainer(mc, tc).fit()
    if int(os.environ.get("RANK", "0")) == 0:
        Path(tc.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(tc.out_dir) / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        print(json.dumps({k: v for k, v in summary.items() if k != "hardware"}, default=str))


if __name__ == "__main__":
    main()

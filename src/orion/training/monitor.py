"""Throughput, MFU and memory monitoring + pluggable experiment trackers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol

import torch


class ThroughputMonitor:
    """Tokens/s, step time, MFU and ETA over a sliding window of steps.

    MFU = achieved FLOP/s / (peak FLOP/s * n_devices), with FLOPs/token from
    ``OrionTransformer.flops_per_token`` (6N + attention term).
    """

    def __init__(self, flops_per_token: int, peak_tflops: float | None, n_devices: int = 1, window: int = 20):
        self.flops_per_token = flops_per_token
        self.peak = peak_tflops * 1e12 * n_devices if peak_tflops else None
        self.window = window
        self.events: list[tuple[float, int]] = []

    def step(self, tokens: int) -> None:
        self.events.append((time.perf_counter(), tokens))
        self.events = self.events[-(self.window + 1) :]

    def stats(self, steps_remaining: int | None = None) -> dict[str, float]:
        if len(self.events) < 2:
            return {}
        dt = self.events[-1][0] - self.events[0][0]
        toks = sum(t for _, t in self.events[1:])
        n = len(self.events) - 1
        out = {"tokens_per_s": toks / dt, "step_time_s": dt / n}
        if self.peak:
            out["mfu"] = toks / dt * self.flops_per_token / self.peak
        if steps_remaining is not None:
            out["eta_h"] = steps_remaining * dt / n / 3600
        return out


def memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "mem_allocated_gb": torch.cuda.memory_allocated(device) / 2**30,
        "mem_peak_gb": torch.cuda.max_memory_allocated(device) / 2**30,
        "mem_reserved_gb": torch.cuda.memory_reserved(device) / 2**30,
    }


class Tracker(Protocol):
    def log(self, metrics: dict[str, Any], step: int) -> None: ...
    def close(self) -> None: ...


class JsonlTracker:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")

    def close(self) -> None:
        pass


class MlflowTracker:
    """Optional: requires ``pip install mlflow``. Logs to a local ``mlruns/`` by default."""

    def __init__(self, experiment: str, run_name: str, params: dict[str, Any]) -> None:
        import mlflow

        self.mlflow = mlflow
        mlflow.set_experiment(experiment)
        mlflow.start_run(run_name=run_name)
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log(self, metrics: dict[str, Any], step: int) -> None:
        self.mlflow.log_metrics(
            {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}, step=step
        )

    def close(self) -> None:
        self.mlflow.end_run()


class WandbTracker:
    """Optional: requires ``pip install wandb`` and ``WANDB_API_KEY`` in the environment."""

    def __init__(self, project: str, run_name: str, params: dict[str, Any]) -> None:
        import wandb

        self.run = wandb.init(project=project, name=run_name, config=params)

    def log(self, metrics: dict[str, Any], step: int) -> None:
        self.run.log(metrics, step=step)

    def close(self) -> None:
        self.run.finish()

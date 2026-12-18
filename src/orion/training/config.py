"""Training configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from orion.model.config import OrionConfig


@dataclass
class TrainConfig:
    seed: int = 1337
    device: str = "cpu"
    batch_size: int = 16
    seq_len: int = 128
    max_steps: int = 300
    warmup_steps: int = 30
    lr: float = 3e-3
    min_lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 10
    log_interval: int = 10
    n_problems: int = 20_000
    val_fraction: float = 0.1
    out_dir: str = "experiments/smoke_cpu"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown train config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_run_config(path: str | Path) -> tuple[OrionConfig, TrainConfig]:
    """Load a YAML file with a ``model:`` section (or ``model_config:`` path) and ``train:``."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if "model_config" in raw:
        model_cfg = OrionConfig.from_yaml(path.parent / raw["model_config"])
        overrides = raw.get("model", {})
        if overrides:
            model_cfg = OrionConfig.from_dict({**model_cfg.to_dict(), **overrides})
    else:
        model_cfg = OrionConfig.from_dict(raw["model"])
    return model_cfg, TrainConfig.from_dict(raw.get("train", {}))

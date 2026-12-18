"""Atomic, verifiable checkpoints with automatic recovery.

Layout: ``<out_dir>/checkpoints/step_<N>.pt`` + ``latest.json`` pointer. Every file is
written to a temporary name and atomically renamed, so a crash (Kaggle/Colab timeout,
preemption) never leaves a half-written "latest" checkpoint. On resume, checkpoints are
tried from newest to oldest; a corrupted file is skipped with a warning.
"""

from __future__ import annotations

import json
import os
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    with open(tmp, "r+b") as f:  # writable handle: fsync on a read-only fd fails on Windows
        os.fsync(f.fileno())
    tmp.replace(path)


def rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class CheckpointManager:
    def __init__(self, out_dir: str | Path, keep_last: int = 3) -> None:
        self.dir = Path(out_dir) / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last

    def save(self, step: int, state: dict[str, Any], is_best: bool = False) -> Path:
        path = self.dir / f"step_{step:08d}.pt"
        _atomic_save({**state, "step": step}, path)
        meta = {"latest": path.name, "step": step}
        tmp = self.dir / "latest.json.tmp"
        tmp.write_text(json.dumps(meta))
        tmp.replace(self.dir / "latest.json")
        if is_best:
            _atomic_save({**state, "step": step}, self.dir / "best.pt")
        self._prune()
        return path

    def _prune(self) -> None:
        ckpts = sorted(self.dir.glob("step_*.pt"))
        for old in ckpts[: -self.keep_last] if self.keep_last > 0 else []:
            old.unlink(missing_ok=True)

    def candidates(self) -> list[Path]:
        return sorted(self.dir.glob("step_*.pt"), reverse=True)

    def load_latest(self, map_location: str | torch.device = "cpu") -> dict[str, Any] | None:
        """Newest loadable checkpoint, or ``None``. Corrupted files are skipped.

        ``weights_only=False`` is required for optimizer/RNG states: only load checkpoints
        produced by your own runs (pickle can execute code).
        """
        for path in self.candidates():
            try:
                state = torch.load(path, map_location=map_location, weights_only=False)
                if "model" not in state or "step" not in state:
                    raise ValueError("missing keys")
                return state
            except Exception as exc:  # noqa: BLE001 - any failure => try an older one
                warnings.warn(f"Skipping unreadable checkpoint {path.name}: {exc}", stacklevel=2)
        return None

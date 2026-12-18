"""Short end-to-end training run (runs in CI, a few seconds on CPU)."""

import json
from pathlib import Path

from orion.model.config import OrionConfig
from orion.training.config import TrainConfig
from orion.training.smoke import run


def test_smoke_training_reduces_val_loss(tmp_path: Path) -> None:
    mcfg = OrionConfig(vocab_size=260, max_seq_len=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    tcfg = TrainConfig(
        batch_size=8,
        seq_len=64,
        max_steps=60,
        warmup_steps=6,
        eval_interval=30,
        eval_batches=4,
        log_interval=10,
        n_problems=2000,
        out_dir=str(tmp_path),
    )
    summary = run(mcfg, tcfg)
    assert summary["final_val_loss"] < summary["initial_val_loss"] - 1.0
    assert (tmp_path / "checkpoint.pt").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["steps"] == 60

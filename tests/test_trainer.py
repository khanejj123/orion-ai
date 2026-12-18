"""Optimised trainer: AMP selection, accumulation, resume exactness, corruption recovery, DDP."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from orion.data.shards import TokenShardDataset, doc_ids_and_positions, write_shard
from orion.data.synthetic import make_arithmetic_problems
from orion.model import OrionConfig
from orion.optimization import HardwareInfo, detect_hardware, select_precision
from orion.tokenizer import ByteTokenizer
from orion.training.checkpoint import CheckpointManager
from orion.training.trainer import Trainer, TrainerConfig

ROOT = Path(__file__).resolve().parents[1]
MODEL = OrionConfig(vocab_size=260, max_seq_len=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2)


@pytest.fixture(scope="module")
def shards(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    d = tmp_path_factory.mktemp("shards")
    tok = ByteTokenizer()
    lines = make_arithmetic_problems(3000, seed=1)

    def ids(ls: list[str]) -> list[int]:
        out: list[int] = []
        for s in ls:
            out += tok.encode(s, add_eos=True)
        return out

    write_shard(d / "train", ids(lines[300:]), tok.EOS, 260)
    write_shard(d / "val", ids(lines[:300]), tok.EOS, 260)
    return str(d / "train.bin"), str(d / "val.bin")


def _cfg(shards: tuple[str, str], out: Path, **kw: object) -> TrainerConfig:
    base = dict(
        train_shards=[shards[0]],
        val_shards=[shards[1]],
        out_dir=str(out),
        device="cpu",
        micro_batch_size=4,
        grad_accum_steps=2,
        seq_len=32,
        max_steps=20,
        warmup_steps=4,
        lr=3e-3,
        eval_interval=10,
        eval_batches=3,
        save_interval=5,
        log_interval=5,
    )
    base.update(kw)
    return TrainerConfig(**base)  # type: ignore[arg-type]


def test_precision_selection_never_assumes_bf16() -> None:
    t4 = HardwareInfo("cuda", "Tesla T4", 2, (7, 5), 15.0, bf16=False, fp16=True, tf32=False)
    a100 = HardwareInfo("cuda", "NVIDIA A100", 1, (8, 0), 40.0, bf16=True, fp16=True, tf32=True)
    assert select_precision(t4) == "fp16"
    assert select_precision(a100) == "bf16"
    with pytest.raises(ValueError):
        select_precision(t4, "bf16")
    assert select_precision(detect_hardware("cpu")) == "fp32"


def test_shard_dataset_deterministic_and_doc_positions(shards: tuple[str, str]) -> None:
    ds = TokenShardDataset([shards[0]], 32, packing_mask=True)
    a, b = ds.batch(4, seed=0, step=3), ds.batch(4, seed=0, step=3)
    assert torch.equal(a.x, b.x) and not torch.equal(a.x, ds.batch(4, seed=0, step=4).x)
    assert a.doc_ids is not None and a.position_ids is not None
    w = torch.tensor([[5, 6, 9, 7, 9, 8]])  # eos=9
    doc, pos = doc_ids_and_positions(w, 9)
    assert doc.tolist() == [[0, 0, 0, 1, 1, 2]] and pos.tolist() == [[0, 1, 2, 0, 1, 0]]


def test_training_reduces_loss_and_writes_artifacts(shards: tuple[str, str], tmp_path: Path) -> None:
    summary = Trainer(MODEL, _cfg(shards, tmp_path, packing_mask=True)).fit()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    vals = [r["val_loss"] for r in rows if "val_loss" in r]
    assert vals[-1] < 5.0  # from ~ln(260)=5.56
    assert summary["steps"] == 20 and "tokens_per_s" in summary
    assert (tmp_path / "checkpoints" / "latest.json").exists()


def test_resume_is_bit_exact(shards: tuple[str, str], tmp_path: Path) -> None:
    full = Trainer(MODEL, _cfg(shards, tmp_path / "a"))
    full.fit()
    # Interrupted run: 10 steps, checkpoint, new process-equivalent Trainer resumes to 20.
    part = Trainer(MODEL, _cfg(shards, tmp_path / "b"))
    for _ in range(10):
        part.train_step()
    part.ckpt.save(part.step, part._state())
    resumed = Trainer(MODEL, _cfg(shards, tmp_path / "b"))
    assert resumed.step == 10
    resumed.fit()
    for (n, p1), p2 in zip(full.raw_model.named_parameters(), resumed.raw_model.parameters(), strict=True):
        assert torch.equal(p1, p2), n


def test_corrupted_latest_checkpoint_falls_back(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path, keep_last=5)
    mgr.save(1, {"model": {"w": torch.ones(1)}})
    p2 = mgr.save(2, {"model": {"w": torch.ones(1) * 2}})
    p2.write_bytes(b"truncated")
    with pytest.warns(UserWarning):
        state = mgr.load_latest()
    assert state is not None and state["step"] == 1


def test_gradient_checkpointing_and_compile_flags_run(shards: tuple[str, str], tmp_path: Path) -> None:
    s = Trainer(MODEL, _cfg(shards, tmp_path, max_steps=3, gradient_checkpointing=True, resume=False)).fit()
    assert s["steps"] == 3


@pytest.mark.skipif(sys.platform != "linux", reason="gloo DDP test on linux CI only")
def test_ddp_two_processes_cpu(shards: tuple[str, str], tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(ROOT / "tests" / "ddp_worker.py"),
        shards[0],
        shards[1],
        str(tmp_path),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-3000:]
    assert "DDP_OK" in res.stdout

"""Fixtures for the Studio tests.

ALL VALUES HERE ARE SYNTHETIC TEST DATA written into pytest's tmp_path. They exercise the ingestion and
serving code paths; they are never copied to artifacts/ and are not results of any real run.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from orion.studio.arch.nb01 import NB01Config, OrionNB01

REPO = Path(__file__).resolve().parents[2]
TEXT = [
    "the cat sat on the mat",
    "a dog ran in the park",
    "the model reads the text",
    "tokens are counted here",
] * 40


def _tokenizer(path: Path) -> int:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        TEXT,
        trainers.BpeTrainer(
            vocab_size=320,
            min_frequency=1,
            special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok.save(str(path))
    return tok.get_vocab_size()


def make_scratch_dir(folder: Path, *, with_weights: bool = True, with_metrics: bool = True) -> NB01Config:
    folder.mkdir(parents=True, exist_ok=True)
    vocab = _tokenizer(folder / "tokenizer.json")
    cfg = NB01Config(vocab=vocab, dim=32, layers=2, heads=4, kv_heads=2, hidden=64, context=32)
    torch.manual_seed(0)
    model = OrionNB01(cfg)
    hist = [
        {
            "step": s,
            "train_loss": 6.0 - 0.01 * s,
            "grad_norm": 1.0,
            "lr": 3e-4,
            "elapsed_s": float(s),
            "tokens_seen": s * 1024,
        }
        for s in range(1, 51)
    ]
    for r in hist[::10]:
        r["val_loss"] = r["train_loss"] + 0.05
    (folder / "history.json").write_text(json.dumps(hist))
    if with_weights:
        torch.save(
            {
                "model": model.state_dict(),
                "config": cfg.to_dict(),
                "step": 50,
                "steps_total": 50,
                "history": hist,
                "best": 5.6,
            },
            folder / "best.pt",
        )
        torch.save(model.state_dict(), folder / "orion_weights.pt")
    if with_metrics:
        n = sum(p.numel() for p in model.parameters())
        (folder / "metrics.json").write_text(
            json.dumps(
                {
                    "corpus": "synthetic-test",
                    "parameters": n,
                    "tokens_seen": 50 * 1024,
                    "test_loss": 5.5,
                    "test_perplexity": math.exp(5.5),
                    "best_step": 50,
                }
            )
        )
    (folder / "data_stats.json").write_text(json.dumps({"train": {"clean_lines": 160}}))
    return cfg


def make_tinker_root(root: Path) -> None:
    (root / "registry").mkdir(parents=True)
    (root / "ledger").mkdir()
    nb = root / "03_gptoss_sft"
    (nb / "eval").mkdir(parents=True)
    (root / "registry" / "03_gptoss_sft.json").write_text(
        json.dumps(
            {
                "checkpoints": {
                    "gptoss.sft.sampler": {
                        "path": "tinker://test-run/sampler_weights/sft",
                        "saved": "2099-01-01 00:00:00",
                        "by": "03_gptoss_sft",
                    }
                },
                "results": {
                    "nb03.sft": {
                        "gsm8k": {"n": 10, "accuracy": 0.5, "ci95": [0.24, 0.76], "truncation_rate": 0.0}
                    }
                },
                "artifacts": {},
            }
        )
    )
    (root / "ledger" / "sft.json").write_text(
        json.dumps(
            {
                "committed_usd": 1.25,
                "tokens": {"gpt-oss-120b": {"prefill": 10, "sample": 20, "train": 30}},
                "calls": 3,
                "failed_calls": 0,
            }
        )
    )
    (nb / "run_state.json").write_text(
        json.dumps(
            {
                "stages": {
                    "pilot": {
                        "done": True,
                        "sampler": "tinker://test-run/sampler_weights/pilot",
                        "finished": "2020-01-01 00:00:00",
                    },
                    "sft": {"done": True, "step": 3},
                },
                "history": {
                    "sft": [
                        {"step": 1, "train_nll": 1.0, "lr": 1e-4, "tokens": 100},
                        {"step": 2, "train_nll": 0.9, "lr": 1e-4, "tokens": 100},
                        {"step": 3, "train_nll": 0.8, "val_nll": 0.85, "lr": 1e-4, "tokens": 100},
                    ]
                },
            }
        )
    )
    rows = [
        {
            "id": f"q{i}",
            "domain": "math",
            "source": "gsm8k",
            "sample": 0,
            "correct": int(i < 3),
            "tokens": 100,
            "truncated": 0,
            "no_answer": 0,
            "stop_reason": "stop",
        }
        for i in range(10)
    ]
    (nb / "eval" / "sft_gsm8k.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


@pytest.fixture
def studio_repo(tmp_path: Path) -> Path:
    """A copy of configs/studio inside tmp_path, so tests never read or write the real artifacts/."""
    shutil.copytree(REPO / "configs" / "studio", tmp_path / "configs" / "studio")
    cfg = yaml.safe_load((tmp_path / "configs/studio/studio.yaml").read_text())
    cfg["sources"] = [s for s in cfg["sources"] if s["type"] != "jsonl_metrics"]
    for s in cfg["sources"]:
        if s["type"] == "scratch_nb01":
            s["declared_config"] = {}  # synthetic model below is not the 12.6M config
    (tmp_path / "configs/studio/studio.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path

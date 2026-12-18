from pathlib import Path

import pytest

from orion.model.config import OrionConfig
from orion.model.transformer import OrionTransformer
from orion.training.config import load_run_config

ROOT = Path(__file__).resolve().parents[1]


def test_derived_ffn_hidden_rounded() -> None:
    cfg = OrionConfig(d_model=256, ffn_multiple_of=64)
    assert cfg.ffn_hidden == 704  # ceil(682.67 / 64) * 64
    assert cfg.ffn_hidden % 64 == 0


@pytest.mark.parametrize(
    "kwargs",
    [dict(d_model=100, n_heads=3), dict(n_heads=4, n_kv_heads=3), dict(d_model=12, n_heads=4)],
)
def test_invalid_configs_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        OrionConfig(**kwargs)


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValueError):
        OrionConfig.from_dict({"d_modle": 64})


@pytest.mark.parametrize(
    "name,lo,hi",
    [("orion-10m", 9e6, 11e6), ("orion-25m", 23e6, 27e6), ("orion-50m", 45e6, 52e6)],
)
def test_shipped_configs_param_budget(name: str, lo: float, hi: float) -> None:
    cfg = OrionConfig.from_yaml(ROOT / "configs" / "model" / f"{name}.yaml")
    n = OrionTransformer(cfg).num_parameters()
    assert lo <= n <= hi, f"{name}: {n:,} params"


def test_smoke_run_config_loads() -> None:
    mcfg, tcfg = load_run_config(ROOT / "configs" / "train" / "smoke_cpu.yaml")
    assert mcfg.vocab_size == 260
    assert tcfg.seq_len <= mcfg.max_seq_len

from __future__ import annotations

import pytest
import torch

from orion.model.config import OrionConfig


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.fixture
def tiny_cfg() -> OrionConfig:
    return OrionConfig(vocab_size=97, max_seq_len=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)

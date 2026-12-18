import pytest
import torch

from orion.inference.generate import generate
from orion.model.config import OrionConfig
from orion.model.transformer import OrionTransformer


def test_cached_incremental_logits_match_full_forward(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg.vocab_size, (2, 24))
    full, _ = model(idx)
    cache = model.new_kv_cache(2)
    prefill, _ = model(idx[:, :10], kv_cache=cache)
    steps = [prefill]
    for t in range(10, 24):
        out, _ = model(idx[:, t : t + 1], kv_cache=cache)
        steps.append(out)
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-5, rtol=1e-4)
    assert cache.pos == 24


def test_cached_multi_token_chunks_match(tiny_cfg: OrionConfig) -> None:
    """Chunked prefill (q_len > 1 with a non-empty cache) exercises the offset mask."""
    model = OrionTransformer(tiny_cfg).eval()
    idx = torch.randint(0, tiny_cfg.vocab_size, (1, 30))
    full, _ = model(idx)
    cache = model.new_kv_cache(1)
    chunks = [model(idx[:, a:b], kv_cache=cache)[0] for a, b in [(0, 7), (7, 19), (19, 30)]]
    torch.testing.assert_close(torch.cat(chunks, 1), full, atol=1e-5, rtol=1e-4)


def test_kv_cache_size_scales_with_kv_heads() -> None:
    base = dict(vocab_size=11, max_seq_len=32, d_model=64, n_layers=2, n_heads=8)
    gqa = OrionTransformer(OrionConfig(**base, n_kv_heads=2)).new_kv_cache(1)
    mha = OrionTransformer(OrionConfig(**base, n_kv_heads=8)).new_kv_cache(1)
    assert mha.nbytes() == 4 * gqa.nbytes()


def test_cache_overflow_raises(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg).eval()
    cache = model.new_kv_cache(1, max_len=8)
    model(torch.zeros(1, 8, dtype=torch.long), kv_cache=cache)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, dtype=torch.long), kv_cache=cache)


def test_greedy_generation_identical_with_and_without_cache(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg).eval()
    prompt = torch.randint(0, tiny_cfg.vocab_size, (2, 5))
    a = generate(model, prompt, 20, temperature=0.0, use_cache=True)
    b = generate(model, prompt, 20, temperature=0.0, use_cache=False)
    assert a.shape == (2, 25)
    assert torch.equal(a, b)

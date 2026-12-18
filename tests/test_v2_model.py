"""ORION V2 architecture: MoE, packing, RoPE scaling, QK-norm, checkpointing, exact params."""

from pathlib import Path

import pytest
import torch

from orion.model import (
    MoEFeedForward,
    OrionConfig,
    OrionTransformer,
    count_parameters,
    document_causal_mask,
    expert_load_cv,
    rope_inv_freq,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(vocab_size=101, max_seq_len=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)


def _variants() -> list[OrionConfig]:
    return [
        OrionConfig(**BASE),
        OrionConfig(**BASE, qk_norm=True, tie_embeddings=False),
        OrionConfig(**BASE, n_experts=4, n_experts_per_token=2, moe_ffn_hidden=48),
        OrionConfig(**BASE, n_experts=4, n_experts_per_token=1, n_shared_experts=1, moe_layer_interval=2),
        OrionConfig(**{**BASE, "bias": True}),
    ]


@pytest.mark.parametrize("cfg", _variants())
def test_analytic_count_matches_module(cfg: OrionConfig) -> None:
    model = OrionTransformer(cfg)
    counts = count_parameters(cfg)
    assert counts.total == model.num_parameters()
    assert counts.active <= counts.total
    if not cfg.is_moe:
        assert counts.active == counts.total


@pytest.mark.parametrize(
    "name,total,active",
    [
        ("orion-v2-20m", 22_025_088, 22_025_088),
        ("orion-v2-100m", 100_684_032, 100_684_032),
        ("orion-v2-300m", 299_421_696, 299_421_696),
        ("orion-v2-moe-a50m", 128_514_048, 50_657_280),
    ],
)
def test_v2_config_exact_param_counts(name: str, total: int, active: int) -> None:
    cfg = OrionConfig.from_yaml(ROOT / "configs" / "model" / f"{name}.yaml")
    counts = count_parameters(cfg)
    assert (counts.total, counts.active) == (total, active)


def test_v2_20m_instantiates_with_exact_count() -> None:
    cfg = OrionConfig.from_yaml(ROOT / "configs" / "model" / "orion-v2-20m.yaml")
    assert OrionTransformer(cfg).num_parameters() == 22_025_088


def test_moe_matches_naive_dense_routing() -> None:
    """Dropless dispatch == explicit per-token loop over the top-k experts."""
    moe = MoEFeedForward(d_model=16, hidden=24, n_experts=4, top_k=2, n_shared=1)
    x = torch.randn(2, 5, 16)
    out, lb, z = moe(x)
    flat = x.reshape(-1, 16)
    probs = moe.router(flat).float().softmax(-1)
    ref = torch.zeros_like(flat)
    for n in range(flat.size(0)):
        p, i = probs[n].topk(2)
        p = p / p.sum()
        for w, e in zip(p, i, strict=True):
            ref[n] += w * moe.experts[int(e)](flat[n : n + 1])[0]
        ref[n] += moe.shared[0](flat[n : n + 1])[0]
    torch.testing.assert_close(out.reshape(-1, 16), ref, atol=1e-5, rtol=1e-4)
    assert lb.item() >= 0.99  # Switch loss is >= 1 up to top-k sampling noise at uniform routing
    assert z.item() > 0
    assert moe.last_stats is not None
    torch.testing.assert_close(moe.last_stats.tokens_per_expert.sum(), torch.tensor(1.0))


def test_moe_load_balance_loss_minimum_for_uniform() -> None:
    moe = MoEFeedForward(d_model=8, hidden=8, n_experts=4, top_k=1)
    with torch.no_grad():
        moe.router.weight.zero_()  # uniform probabilities
    _, lb, _ = moe(torch.randn(64, 8))
    # With all-equal probs P_e = 1/E, so loss = E * sum_e f_e / E = 1 exactly.
    torch.testing.assert_close(lb, torch.tensor(1.0))
    assert moe.last_stats is not None and expert_load_cv(moe.last_stats) >= 0.0


def test_moe_model_trains_and_reports_aux() -> None:
    cfg = OrionConfig(**BASE, n_experts=4, n_experts_per_token=2)
    model = OrionTransformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(idx, idx)
    assert loss is not None
    aux = model.last_aux
    assert aux.ce_loss is not None and aux.moe_aux_loss is not None and aux.moe_z_loss is not None
    expected = aux.ce_loss + cfg.moe_aux_loss_coef * aux.moe_aux_loss + cfg.moe_z_loss_coef * aux.moe_z_loss
    torch.testing.assert_close(loss.detach(), expected)
    loss.backward()
    assert model.blocks[0].ffn.router.weight.grad is not None  # type: ignore[union-attr]


def test_moe_kv_cache_consistency() -> None:
    cfg = OrionConfig(**BASE, n_experts=4, n_experts_per_token=2)
    model = OrionTransformer(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 20))
    full, _ = model(idx)
    cache = model.new_kv_cache(1)
    parts = [model(idx[:, :12], kv_cache=cache)[0]] + [
        model(idx[:, t : t + 1], kv_cache=cache)[0] for t in range(12, 20)
    ]
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-5, rtol=1e-4)


def test_packing_equals_separate_documents() -> None:
    """Two packed documents with doc mask + reset positions == running each alone."""
    cfg = OrionConfig(**BASE)
    model = OrionTransformer(cfg).eval()
    a = torch.randint(0, cfg.vocab_size, (1, 7))
    b = torch.randint(0, cfg.vocab_size, (1, 9))
    packed = torch.cat([a, b], 1)
    doc_ids = torch.tensor([[0] * 7 + [1] * 9])
    pos = torch.tensor([list(range(7)) + list(range(9))])
    out, _ = model(packed, position_ids=pos, doc_ids=doc_ids)
    torch.testing.assert_close(out[:, :7], model(a)[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out[:, 7:], model(b)[0], atol=1e-5, rtol=1e-4)


def test_document_mask_structure() -> None:
    m = document_causal_mask(torch.tensor([[0, 0, 1, 1]]))[0, 0]
    expected = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]], dtype=torch.bool)
    assert torch.equal(m, expected)


def test_rope_scaling_properties() -> None:
    base = rope_inv_freq(64, 10_000.0)
    lin = rope_inv_freq(64, 10_000.0, "linear", 4.0)
    ntk = rope_inv_freq(64, 10_000.0, "ntk", 4.0)
    torch.testing.assert_close(lin, base / 4)
    torch.testing.assert_close(ntk[0], base[0])  # highest frequency unchanged
    torch.testing.assert_close(ntk[-1], base[-1] / 4, rtol=1e-4, atol=0)  # lowest divided by s
    assert torch.equal(rope_inv_freq(64, 10_000.0, "ntk", 1.0), base)


def test_long_context_forward_with_scaling() -> None:
    cfg = OrionConfig(**{**BASE, "max_seq_len": 256}, rope_scaling="linear", rope_scaling_factor=4.0)
    model = OrionTransformer(cfg).eval()
    logits, _ = model(torch.randint(0, cfg.vocab_size, (1, 256)))
    assert torch.isfinite(logits).all()


def test_gradient_checkpointing_same_grads() -> None:
    torch.manual_seed(0)
    cfg = OrionConfig(**BASE, n_experts=2, n_experts_per_token=1)
    m1 = OrionTransformer(cfg)
    m2 = OrionTransformer(OrionConfig(**{**cfg.to_dict(), "gradient_checkpointing": True}))
    m2.load_state_dict(m1.state_dict())
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    for m in (m1, m2):
        m.train()
        _, loss = m(idx, idx)
        assert loss is not None
        loss.backward()
    for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-4, msg=n)


def test_native_gqa_matches_repeat() -> None:
    m1 = OrionTransformer(OrionConfig(**BASE, gqa_impl="repeat")).eval()
    m2 = OrionTransformer(OrionConfig(**BASE, gqa_impl="native")).eval()
    m2.load_state_dict(m1.state_dict())
    idx = torch.randint(0, BASE["vocab_size"], (2, 16))
    torch.testing.assert_close(m1(idx)[0], m2(idx)[0], atol=1e-5, rtol=1e-4)


def test_flops_estimate_uses_active_params() -> None:
    dense = OrionTransformer(OrionConfig(**BASE))
    moe = OrionTransformer(OrionConfig(**BASE, n_experts=8, n_experts_per_token=1))
    # One active expert of the same width => same per-token FLOPs except the router.
    assert 0 < moe.flops_per_token(16) - dense.flops_per_token(16) < 6 * 2 * 64 * 8 + 1

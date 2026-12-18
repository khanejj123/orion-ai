import pytest
import torch

from orion.model.attention import (
    GroupedQueryAttention,
    causal_mask,
    reference_attention,
    repeat_kv,
)
from orion.model.config import OrionConfig
from orion.model.rope import RotaryEmbedding


def test_causal_mask_square_and_offset() -> None:
    m = causal_mask(3, 3, torch.device("cpu"))
    assert torch.equal(m, torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool))
    m = causal_mask(2, 5, torch.device("cpu"))  # 3 cached positions + 2 new queries
    assert torch.equal(m, torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool))


def test_repeat_kv_grouping() -> None:
    x = torch.arange(2).float().view(1, 2, 1, 1)  # two KV heads: values 0, 1
    y = repeat_kv(x, 3)
    assert y.view(-1).tolist() == [0, 0, 0, 1, 1, 1]


def _module(cfg: OrionConfig) -> tuple[GroupedQueryAttention, RotaryEmbedding]:
    return GroupedQueryAttention(cfg, 0).eval(), RotaryEmbedding(cfg.head_dim, cfg.max_seq_len)


def test_attention_matches_reference(tiny_cfg: OrionConfig) -> None:
    attn, rope = _module(tiny_cfg)
    x = torch.randn(2, 10, tiny_cfg.d_model)
    cos, sin = rope(0, 10)
    out = attn(x, cos, sin)

    from orion.model.rope import apply_rope

    b, t, h, hk, d = 2, 10, tiny_cfg.n_heads, tiny_cfg.n_kv_heads, tiny_cfg.head_dim
    q = apply_rope(attn.wq(x).view(b, t, h, d).transpose(1, 2), cos, sin)
    k = apply_rope(attn.wk(x).view(b, t, hk, d).transpose(1, 2), cos, sin)
    v = attn.wv(x).view(b, t, hk, d).transpose(1, 2)
    ref = reference_attention(q, repeat_kv(k, h // hk), repeat_kv(v, h // hk), causal_mask(t, t, x.device))
    ref = attn.wo(ref.transpose(1, 2).reshape(b, t, h * d))
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


def test_attention_is_causal(tiny_cfg: OrionConfig) -> None:
    """Changing a future token must not change earlier outputs."""
    attn, rope = _module(tiny_cfg)
    x = torch.randn(1, 12, tiny_cfg.d_model)
    x2 = x.clone()
    x2[:, 8:] = torch.randn(1, 4, tiny_cfg.d_model)
    cos, sin = rope(0, 12)
    y1, y2 = attn(x, cos, sin), attn(x2, cos, sin)
    torch.testing.assert_close(y1[:, :8], y2[:, :8])
    assert not torch.allclose(y1[:, 8:], y2[:, 8:])


def test_gqa_equals_mha_with_duplicated_kv_weights() -> None:
    """GQA with Hkv heads == MHA whose K/V projections duplicate each KV head n_rep times."""
    gqa_cfg = OrionConfig(vocab_size=11, max_seq_len=32, d_model=64, n_layers=1, n_heads=8, n_kv_heads=2)
    mha_cfg = OrionConfig(vocab_size=11, max_seq_len=32, d_model=64, n_layers=1, n_heads=8, n_kv_heads=8)
    gqa, rope = _module(gqa_cfg)
    mha, _ = _module(mha_cfg)
    d, n_rep = gqa_cfg.head_dim, gqa_cfg.n_rep
    with torch.no_grad():
        mha.wq.weight.copy_(gqa.wq.weight)
        mha.wo.weight.copy_(gqa.wo.weight)
        for name in ("wk", "wv"):
            w = getattr(gqa, name).weight.view(gqa_cfg.n_kv_heads, d, -1)
            getattr(mha, name).weight.copy_(w.repeat_interleave(n_rep, dim=0).reshape(-1, 64))
    x = torch.randn(2, 9, 64)
    cos, sin = rope(0, 9)
    torch.testing.assert_close(gqa(x, cos, sin), mha(x, cos, sin), atol=1e-5, rtol=1e-4)


def test_gqa_has_fewer_kv_params() -> None:
    gqa = GroupedQueryAttention(OrionConfig(d_model=64, n_heads=8, n_kv_heads=2), 0)
    mha = GroupedQueryAttention(OrionConfig(d_model=64, n_heads=8, n_kv_heads=8), 0)
    assert gqa.wk.weight.numel() * 4 == mha.wk.weight.numel()


@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_attention_mqa_gqa_mha_shapes(n_kv_heads: int) -> None:
    cfg = OrionConfig(d_model=64, n_heads=4, n_kv_heads=n_kv_heads, max_seq_len=16)
    attn, rope = _module(cfg)
    cos, sin = rope(0, 16)
    assert attn(torch.randn(3, 16, 64), cos, sin).shape == (3, 16, 64)

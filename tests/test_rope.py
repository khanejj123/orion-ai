import torch

from orion.model.rope import RotaryEmbedding, apply_rope


def _rot(x: torch.Tensor, rope: RotaryEmbedding, pos: int) -> torch.Tensor:
    cos, sin = rope(pos, 1)
    return apply_rope(x.view(1, 1, 1, -1), cos, sin).view(-1)


def test_rope_preserves_norm() -> None:
    rope = RotaryEmbedding(32, 128)
    x = torch.randn(2, 4, 50, 32)
    cos, sin = rope(0, 50)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_rope_position_zero_is_identity() -> None:
    rope = RotaryEmbedding(16, 8)
    x = torch.randn(16)
    torch.testing.assert_close(_rot(x, rope, 0), x)


def test_rope_dot_product_depends_only_on_relative_position() -> None:
    rope = RotaryEmbedding(32, 256)
    q, k = torch.randn(32), torch.randn(32)
    d1 = _rot(q, rope, 10) @ _rot(k, rope, 3)
    d2 = _rot(q, rope, 110) @ _rot(k, rope, 103)
    d3 = _rot(q, rope, 10) @ _rot(k, rope, 4)
    torch.testing.assert_close(d1, d2, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(d1, d3, atol=1e-4)


def test_rope_offset_slicing_matches_full_table() -> None:
    rope = RotaryEmbedding(8, 32)
    cos_full, sin_full = rope(0, 32)
    cos, sin = rope(5, 3)
    torch.testing.assert_close(cos, cos_full[5:8])
    torch.testing.assert_close(sin, sin_full[5:8])

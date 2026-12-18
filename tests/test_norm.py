import torch

from orion.model.norm import RMSNorm


def test_rmsnorm_unit_rms_and_matches_formula() -> None:
    norm = RMSNorm(32, eps=1e-6)
    x = torch.randn(4, 7, 32) * 5 + 3
    y = norm(x)
    rms = y.pow(2).mean(-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=0)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(y, ref)


def test_rmsnorm_scale_invariance_and_gain() -> None:
    norm = RMSNorm(16)
    with torch.no_grad():
        norm.weight.fill_(2.0)
    x = torch.randn(3, 16)
    torch.testing.assert_close(norm(x), norm(10 * x), atol=1e-5, rtol=1e-5)
    assert torch.allclose(norm(x).pow(2).mean(-1).sqrt(), torch.full((3,), 2.0), atol=1e-4)


def test_rmsnorm_preserves_dtype() -> None:
    norm = RMSNorm(8).to(torch.bfloat16)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    assert norm(x).dtype == torch.bfloat16

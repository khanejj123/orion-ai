import pytest
import torch

transformers = pytest.importorskip("transformers")

from orion.hf import OrionForCausalLM, export_to_llama, register_auto_classes  # noqa: E402
from orion.model import OrionConfig, OrionTransformer  # noqa: E402

BASE = dict(vocab_size=101, max_seq_len=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)


def test_llama_export_logits_identical() -> None:
    model = OrionTransformer(OrionConfig(**BASE)).eval()
    llama = export_to_llama(model)
    idx = torch.randint(0, 101, (2, 20))
    with torch.no_grad():
        ours, _ = model(idx)
        theirs = llama(idx).logits
    torch.testing.assert_close(ours, theirs, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "extra",
    [dict(rope_theta=500_000.0), dict(rope_scaling="linear", rope_scaling_factor=4.0), dict(n_kv_heads=1)],
)
def test_llama_export_nondefault_rope(extra: dict) -> None:  # type: ignore[type-arg]
    model = OrionTransformer(OrionConfig(**{**BASE, **extra})).eval()
    llama = export_to_llama(model)
    idx = torch.randint(0, 101, (1, 60))
    with torch.no_grad():
        torch.testing.assert_close(model(idx)[0], llama(idx).logits, atol=1e-4, rtol=1e-4)


def test_llama_export_untied_and_generation() -> None:
    model = OrionTransformer(OrionConfig(**BASE, tie_embeddings=False)).eval()
    llama = export_to_llama(model)
    idx = torch.randint(0, 101, (1, 5))
    from orion.inference import generate

    ours = generate(model, idx, 10, temperature=0.0)
    theirs = llama.generate(idx, max_new_tokens=10, do_sample=False, pad_token_id=0)
    assert torch.equal(ours, theirs)


def test_moe_export_refused() -> None:
    with pytest.raises(ValueError):
        export_to_llama(OrionTransformer(OrionConfig(**BASE, n_experts=2, n_experts_per_token=1)))


@pytest.mark.parametrize("moe", [False, True])
def test_hf_wrapper_roundtrip(tmp_path, moe: bool) -> None:  # type: ignore[no-untyped-def]
    cfg = OrionConfig(**BASE, n_experts=4 if moe else 0, n_experts_per_token=2)
    model = OrionTransformer(cfg).eval()
    hf = OrionForCausalLM.from_orion(model).eval()
    hf.save_pretrained(tmp_path)
    register_auto_classes()
    loaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    idx = torch.randint(0, 101, (1, 12))
    with torch.no_grad():
        torch.testing.assert_close(loaded(idx).logits, model(idx)[0])
        out = loaded(idx, labels=idx)
    assert out.loss is not None and torch.isfinite(out.loss)
    gen = loaded.generate(idx, max_new_tokens=4, do_sample=False, pad_token_id=0)
    assert gen.shape == (1, 16)

import math

import torch

from orion.model.config import OrionConfig
from orion.model.transformer import OrionTransformer


def test_forward_shapes_and_loss(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg)
    idx = torch.randint(0, tiny_cfg.vocab_size, (3, 20))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 20, tiny_cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    logits, loss = model(idx)
    assert loss is None


def test_initial_loss_close_to_uniform(tiny_cfg: OrionConfig) -> None:
    """With small init the model starts near the uniform distribution: loss ~= ln V."""
    model = OrionTransformer(tiny_cfg)
    idx = torch.randint(0, tiny_cfg.vocab_size, (8, 32))
    _, loss = model(idx, torch.roll(idx, -1, 1))
    assert loss is not None
    assert abs(loss.item() - math.log(tiny_cfg.vocab_size)) < 0.1


def test_tied_embeddings_and_param_count(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg)
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    untied = OrionTransformer(OrionConfig(**{**tiny_cfg.to_dict(), "tie_embeddings": False}))
    diff = untied.num_parameters() - model.num_parameters()
    assert diff == tiny_cfg.vocab_size * tiny_cfg.d_model


def test_analytic_param_count(tiny_cfg: OrionConfig) -> None:
    c = tiny_cfg
    d, hd, f = c.d_model, c.head_dim, c.ffn_hidden
    assert f is not None
    attn = d * (c.n_heads * hd) * 2 + d * (c.n_kv_heads * hd) * 2
    block = attn + 3 * d * f + 2 * d
    expected = c.vocab_size * d + c.n_layers * block + d
    assert OrionTransformer(c).num_parameters() == expected


def test_ignore_index_masks_targets(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg)
    idx = torch.randint(0, tiny_cfg.vocab_size, (2, 10))
    tgt = idx.clone()
    tgt[:, :5] = -100
    logits, loss = model(idx, tgt)
    ref = torch.nn.functional.cross_entropy(
        logits[:, 5:].reshape(-1, tiny_cfg.vocab_size), tgt[:, 5:].reshape(-1)
    )
    assert loss is not None
    torch.testing.assert_close(loss, ref)


def test_backward_populates_all_grads(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg)
    idx = torch.randint(0, tiny_cfg.vocab_size, (2, 16))
    _, loss = model(idx, idx)
    assert loss is not None
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_can_overfit_single_batch(tiny_cfg: OrionConfig) -> None:
    """Sanity check of the full optimisation path: memorise one fixed batch."""
    model = OrionTransformer(tiny_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    idx = torch.randint(0, tiny_cfg.vocab_size, (4, 17))
    x, y = idx[:, :-1], idx[:, 1:]
    for _ in range(150):
        _, loss = model(x, y)
        assert loss is not None
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_max_seq_len_enforced(tiny_cfg: OrionConfig) -> None:
    model = OrionTransformer(tiny_cfg)
    idx = torch.zeros(1, tiny_cfg.max_seq_len + 1, dtype=torch.long)
    try:
        model(idx)
    except ValueError:
        return
    raise AssertionError("expected ValueError")

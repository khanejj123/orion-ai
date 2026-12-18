"""Autoregressive sampling with KV cache."""

from __future__ import annotations

import torch

from orion.model.transformer import OrionTransformer


def sample_next(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample token ids ``(B, 1)`` from last-position logits ``(B, V)``.

    ``temperature == 0`` means greedy decoding.
    """
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits.float(), dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: OrionTransformer,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    use_cache: bool = True,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Extend ``idx`` ``(B, T)`` by up to ``max_new_tokens`` tokens.

    With ``use_cache=True`` the prompt is processed once (prefill) and each new
    token costs one single-position forward pass (decode), i.e. O(T) instead of
    O(T^2) recomputation. Stops early only when *every* sequence emitted ``eos_id``.
    """
    model.eval()
    max_len = model.cfg.max_seq_len
    if idx.size(1) + max_new_tokens > max_len:
        raise ValueError("prompt + max_new_tokens exceeds the model context length")
    cache = model.new_kv_cache(idx.size(0)) if use_cache else None
    finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    step_input = idx
    for _ in range(max_new_tokens):
        if cache is None:
            logits, _ = model(idx)
        else:
            logits, _ = model(step_input, kv_cache=cache)
        nxt = sample_next(logits[:, -1, :], temperature, top_k, generator)
        idx = torch.cat([idx, nxt], dim=1)
        step_input = nxt
        if eos_id is not None:
            finished |= nxt.squeeze(1) == eos_id
            if bool(finished.all()):
                break
    return idx

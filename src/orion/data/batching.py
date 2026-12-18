"""Variable-length batching for SFT / evaluation: dynamic token-budget batches and packing."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch


def token_budget_batches(
    lengths: Sequence[int], max_tokens: int, shuffle: bool = True, seed: int = 0, bucket_size: int = 100
) -> list[list[int]]:
    """Group example indices so that ``len(batch) * max_len(batch) <= max_tokens``.

    Examples are sorted by length inside buckets of ``bucket_size * avg_batch`` to keep
    padding low while preserving randomness across buckets. Returns lists of indices.
    """
    idx = list(range(len(lengths)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(idx)
    chunk = max(1, bucket_size)
    ordered: list[int] = []
    for s in range(0, len(idx), chunk * 8):
        ordered.extend(sorted(idx[s : s + chunk * 8], key=lambda i: lengths[i]))
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for i in ordered:
        L = lengths[i]
        if max_tokens < L:
            raise ValueError(f"example {i} has {L} tokens > max_tokens={max_tokens}")
        new_max = max(cur_max, L)
        if cur and new_max * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, new_max = [], L
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def padding_efficiency(lengths: Sequence[int], batches: list[list[int]]) -> float:
    """Real tokens / padded tokens (1.0 = no padding)."""
    real = sum(lengths[i] for b in batches for i in b)
    padded = sum(len(b) * max(lengths[i] for i in b) for b in batches)
    return real / padded


def pack_examples(
    examples: Sequence[Sequence[int]], seq_len: int, labels: Sequence[Sequence[int]] | None = None
) -> list[dict[str, torch.Tensor]]:
    """First-fit-decreasing bin packing of examples into rows of ``seq_len`` tokens.

    Each row carries ``doc_ids`` and ``position_ids`` so the model can apply the
    block-diagonal causal mask (no cross-example attention). ``targets`` are already shifted
    *within* each example (``targets[t]`` is the label of token ``t + 1`` of the same example;
    the last token of every example gets -100), so they can be passed directly to
    ``OrionTransformer(input_ids, targets, ...)``. ``labels`` (aligned with inputs, -100 =
    ignore, e.g. prompt tokens) default to the inputs. Padding gets -100 and its own doc id.
    """
    order = sorted(range(len(examples)), key=lambda i: -len(examples[i]))
    bins: list[list[int]] = []
    space: list[int] = []
    for i in order:
        n = len(examples[i])
        if n > seq_len:
            raise ValueError(f"example {i} longer than seq_len")
        for b, free in enumerate(space):
            if free >= n:
                bins[b].append(i)
                space[b] -= n
                break
        else:
            bins.append([i])
            space.append(seq_len - n)
    rows: list[dict[str, torch.Tensor]] = []
    for members in bins:
        ids: list[int] = []
        lab: list[int] = []
        doc: list[int] = []
        pos: list[int] = []
        for d, i in enumerate(members):
            ex = list(examples[i])
            ids += ex
            aligned = list(labels[i]) if labels is not None else ex
            lab += aligned[1:] + [-100]
            doc += [d] * len(ex)
            pos += list(range(len(ex)))
        pad = seq_len - len(ids)
        ids += [0] * pad
        lab += [-100] * pad
        doc += [len(members)] * pad
        pos += list(range(pad))
        rows.append(
            {
                "input_ids": torch.tensor(ids),
                "targets": torch.tensor(lab),
                "doc_ids": torch.tensor(doc),
                "position_ids": torch.tensor(pos),
            }
        )
    return rows

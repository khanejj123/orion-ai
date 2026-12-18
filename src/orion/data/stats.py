"""Token distribution analysis for a tokenised corpus."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np


def token_statistics(
    docs: Sequence[Sequence[int]],
    vocab_size: int,
    n_chars: int | None = None,
    decode: Callable[[list[int]], str] | None = None,
    top_k: int = 20,
) -> dict[str, object]:
    """Corpus statistics: size, length percentiles, unigram entropy, vocab coverage,
    compression (chars/token) and the most frequent tokens.

    Unigram entropy :math:`H = -\\sum_v p_v \\log_2 p_v` bounds the loss of a context-free
    model (in bits/token); a trained LM should beat ``H * ln 2`` nats by a wide margin.
    """
    lengths = np.array([len(d) for d in docs], dtype=np.int64)
    counts: Counter[int] = Counter()
    for d in docs:
        counts.update(d)
    total = int(lengths.sum())
    probs = np.array(list(counts.values()), dtype=np.float64) / max(1, total)
    entropy = float(-(probs * np.log2(probs)).sum()) if total else 0.0
    out: dict[str, object] = {
        "n_docs": len(docs),
        "n_tokens": total,
        "tokens_per_doc": {
            p: float(np.percentile(lengths, p)) if len(lengths) else 0.0 for p in (5, 25, 50, 75, 95, 99)
        },
        "mean_tokens_per_doc": float(lengths.mean()) if len(lengths) else 0.0,
        "unigram_entropy_bits": entropy,
        "unigram_entropy_nats": entropy * math.log(2),
        "vocab_used": len(counts),
        "vocab_coverage": len(counts) / vocab_size,
        "top_tokens": [
            {"id": t, "count": c, "frac": c / max(1, total), **({"text": decode([t])} if decode else {})}
            for t, c in counts.most_common(top_k)
        ],
    }
    if n_chars is not None and total:
        out["chars_per_token"] = n_chars / total
    return out

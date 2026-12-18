"""Data engineering: quality filters, MinHash, contamination, stats, versioning, curriculum,
batching, BPE and the end-to-end pipeline (offline, with injected documents)."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from orion.data.batching import pack_examples, padding_efficiency, token_budget_batches
from orion.data.contamination import ContaminationIndex
from orion.data.curriculum import MixtureSchedule, MixtureShardDataset, Stage, difficulty_curriculum
from orion.data.minhash import (
    MinHasher,
    estimate_jaccard,
    jaccard,
    lsh_candidate_probability,
    near_duplicate_clusters,
    shingles,
)
from orion.data.pipeline import CorpusPipeline, Doc, PipelineConfig
from orion.data.quality import normalize_text, quality_reasons
from orion.data.shards import write_shard
from orion.data.sources import SOURCES
from orion.data.stats import token_statistics
from orion.data.versioning import verify_manifest
from orion.model import OrionConfig, OrionTransformer
from orion.tokenizer.bpe import BPETokenizer

WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "that",
    "for",
    "it",
    "with",
    "as",
    "was",
    "on",
    "be",
    "by",
    "this",
    "are",
    "from",
    "at",
    "an",
    "which",
    "learning",
    "model",
    "energy",
    "cell",
    "theorem",
    "number",
    "function",
    "data",
    "equation",
    "system",
    "value",
]


def _text(seed: int, n: int = 120) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n)) + "."


# ---------------------------------------------------------------- quality
def test_quality_filters_keep_good_reject_bad() -> None:
    good = (
        "The derivative of a function measures how quickly its value changes when the input moves. "
        "In physics, velocity is the derivative of position with respect to time, and acceleration "
        "is the derivative of velocity. Engineers use these ideas to design bridges that remain stable "
        "under changing loads. A student who understands limits can prove the basic rules of "
        "differentiation, such as the product rule and the chain rule, and then apply them to "
        "optimisation problems in economics, biology and computer science."
    )
    assert quality_reasons(good) == []
    assert "too_short" in quality_reasons("hello world")
    assert "duplicate_lines" in quality_reasons("\n".join(["same line is repeated here"] * 40))
    assert "symbol_ratio" in quality_reasons(("# " * 30 + "the cat and the dog ") * 5)


def test_quality_is_math_aware() -> None:
    latex = (
        "Let $f(x) = \\int_0^x e^{-t^2} dt$ then $f'(x) = e^{-x^2}$ and the limit is "
        "\\frac{\\sqrt{\\pi}}{2} as x \\to \\infty . "
    ) * 6
    assert "alpha_words" not in quality_reasons(latex, "math")


def test_normalize_text() -> None:
    assert normalize_text("a  \r\nb\n\n\n\nc ") == "a\nb\n\nc"


# ---------------------------------------------------------------- MinHash
def test_minhash_estimates_jaccard() -> None:
    a, b = shingles(_text(1, 400)), shingles(_text(1, 400)[:1500] + " " + _text(2, 100))
    mh = MinHasher(num_perm=256, seed=0)
    est = estimate_jaccard(mh.signature(a), mh.signature(b))
    assert abs(est - jaccard(a, b)) < 0.1


def test_near_duplicate_clusters() -> None:
    base = _text(10, 300)
    near = base.replace("model", "models", 1) + " extra words here"
    other = _text(11, 300)
    reps = near_duplicate_clusters([base, other, near, base])
    assert reps[0] == 0 and reps[1] == 1 and reps[2] == 0 and reps[3] == 0


def test_lsh_s_curve() -> None:
    assert lsh_candidate_probability(0.9, 16, 8) > 0.99
    assert lsh_candidate_probability(0.3, 16, 8) < 0.01


# ---------------------------------------------------------------- contamination
def test_contamination_detects_benchmark_text() -> None:
    idx = ContaminationIndex(n=8)
    q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May."
    idx.add_benchmark(
        "gsm8k-test", [("0", q), ("1", "A completely different question about trains and speed.")]
    )
    leaked = "Forum post: " + q.upper() + " How many clips did she sell?"
    assert {h.item_id for h in idx.check("d1", leaked)} == {"0"}
    assert idx.check("d2", _text(3)) == []
    rep = idx.report([("d1", leaked), ("d2", _text(3))])
    assert rep["flagged_docs"] == ["d1"] and rep["contamination_rate"]["gsm8k-test"] == 0.5


# ---------------------------------------------------------------- stats / versioning
def test_token_statistics() -> None:
    s = token_statistics([[1, 1, 2, 3], [1, 2]], vocab_size=10, n_chars=12)
    assert s["n_tokens"] == 6 and s["vocab_used"] == 3 and s["chars_per_token"] == 2.0
    p = np.array([3, 2, 1]) / 6
    assert abs(s["unigram_entropy_bits"] - float(-(p * np.log2(p)).sum())) < 1e-9


def test_licence_guard() -> None:
    assert SOURCES["numinamath-cot"].commercial_use is False
    with pytest.raises(ValueError):
        CorpusPipeline(PipelineConfig(sources=["numinamath-cot"])).check_licences()
    with pytest.raises(ValueError):
        CorpusPipeline(PipelineConfig(sources=["gsm8k-test"])).check_licences()


# ---------------------------------------------------------------- curriculum / batching
def test_mixture_schedule() -> None:
    sch = MixtureSchedule([Stage(0.5, {"web": 0.9, "math": 0.1}), Stage(1.0, {"web": 0.5, "math": 0.5})])
    assert sch.weights_at(0.2) == {"math": 0.1, "web": 0.9}
    assert sch.weights_at(0.9) == {"math": 0.5, "web": 0.5}
    smooth = MixtureSchedule(sch.stages, interpolate=True)
    assert abs(smooth.weights_at(0.25)["math"] - 0.3) < 1e-9


def test_mixture_dataset_follows_schedule(tmp_path: Path) -> None:
    write_shard(tmp_path / "web", [1] * 5000, 0, 10)
    write_shard(tmp_path / "math", [2] * 5000, 0, 10)
    sch = MixtureSchedule([Stage(0.5, {"web": 1.0, "math": 0.0}), Stage(1.0, {"web": 0.0, "math": 1.0})])
    ds = MixtureShardDataset({"web": [tmp_path / "web.bin"], "math": [tmp_path / "math.bin"]}, 16, sch, 100)
    assert (ds.batch(4, 0, step=10).x == 1).all() and (ds.batch(4, 0, step=90).x == 2).all()


def test_difficulty_curriculum() -> None:
    stages = difficulty_curriculum(list(range(9)), lambda x: -x, 3)
    assert stages[0] == [8, 7, 6]


def test_token_budget_batches_and_packing() -> None:
    r = random.Random(0)
    lengths = [r.randint(5, 200) for _ in range(500)]
    batches = token_budget_batches(lengths, max_tokens=1024)
    assert sorted(i for b in batches for i in b) == list(range(500))
    assert all(len(b) * max(lengths[i] for i in b) <= 1024 for b in batches)
    naive = [list(range(i, min(i + 8, 500))) for i in range(0, 500, 8)]
    assert padding_efficiency(lengths, batches) > padding_efficiency(lengths, naive)

    rows = pack_examples([[1, 2, 3], [4, 5], [6, 7, 8, 9]], seq_len=6)
    assert len(rows) == 2
    r0 = rows[0]
    assert r0["input_ids"].tolist()[:4] == [6, 7, 8, 9]
    assert r0["targets"].tolist()[:4] == [7, 8, 9, -100]  # no cross-example target


def test_packed_rows_train_like_separate_examples() -> None:
    cfg = OrionConfig(vocab_size=20, max_seq_len=16, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1)
    model = OrionTransformer(cfg).eval()
    exs = [[1, 2, 3, 4], [5, 6, 7]]
    row = pack_examples(exs, seq_len=8)[0]
    _, packed_loss = model(
        row["input_ids"][None],
        row["targets"][None],
        position_ids=row["position_ids"][None],
        doc_ids=row["doc_ids"][None],
    )
    losses, n = 0.0, 0
    for ex in exs:
        t = torch.tensor([ex])
        _, loss_i = model(t[:, :-1], t[:, 1:])
        losses += float(loss_i.detach()) * (len(ex) - 1)
        n += len(ex) - 1
    assert packed_loss is not None
    assert abs(float(packed_loss) - losses / n) < 1e-5


# ---------------------------------------------------------------- BPE
def test_bpe_digit_split_and_roundtrip() -> None:
    corpus = [_text(i, 50) + f" {i * 37} + {i} = {i * 38}" for i in range(300)]
    tok = BPETokenizer.train(corpus, vocab_size=400)
    s = "The theorem 12345 holds; déjà vu ∑ x²."
    assert tok.decode(tok.encode(s)) == s
    digits = [tok.tok.id_to_token(i) for i in tok.encode("12345")]
    assert digits == list("12345")


# ---------------------------------------------------------------- end-to-end
def test_pipeline_end_to_end(tmp_path: Path) -> None:
    gsm_q = "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins."
    docs = [Doc(f"web/{i}", "fineweb-edu", _text(i)) for i in range(60)]
    docs += [
        Doc("dup/exact", "fineweb-edu", docs[0].text),
        Doc("dup/near", "fineweb-edu", docs[1].text + " ok"),
    ]
    docs += [Doc("bad/short", "fineweb-edu", "too short")]
    docs += [Doc("leak/0", "fineweb-edu", _text(99) + " " + gsm_q + " " + _text(98))]
    cfg = PipelineConfig(
        name="test",
        sources=["fineweb-edu"],
        out_dir=str(tmp_path),
        vocab_size=300,
        contamination_ngram=8,
        val_fraction=0.1,
    )
    m = CorpusPipeline(cfg).run(docs, {"gsm8k-test": [("q0", gsm_q)]})
    rej = m.stage_counts["rejections"]
    assert rej["exact_duplicate"] == 1 and rej["near_duplicate"] >= 1
    assert rej["benchmark_contamination"] == 1 and rej.get("quality:too_short") == 1
    assert m.stage_counts["after_decontamination"] == 60
    assert verify_manifest(tmp_path) == []
    (tmp_path / "train_000.bin").write_bytes(b"\x00\x00")
    assert verify_manifest(tmp_path)  # tampering detected

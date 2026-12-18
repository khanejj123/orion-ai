"""End-to-end corpus pipeline:

    stream -> normalise -> quality filter -> exact dedup -> MinHash near-dedup
           -> benchmark decontamination -> split train/val -> tokenise -> shards
           -> statistics + versioned manifest

Every stage records how many documents it removed and why (``stage_counts``), so a dataset
card can be generated from the manifest. Designed for bounded, resumable runs on a single
machine (Kaggle / Colab): use ``max_docs_per_source`` and HF streaming; nothing is fully
downloaded.

    python -m orion.data.pipeline --config configs/data/math_web_small.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from orion.data.contamination import ContaminationIndex
from orion.data.minhash import near_duplicate_clusters
from orion.data.quality import QualityConfig, normalize_text, quality_reasons
from orion.data.shards import write_shard
from orion.data.sources import SOURCES, stream_source
from orion.data.stats import token_statistics
from orion.data.versioning import DatasetManifest


class Tokenizer(Protocol):
    @property
    def vocab_size(self) -> int: ...
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...


@dataclass
class PipelineConfig:
    name: str = "orion-corpus"
    sources: list[str] = field(default_factory=lambda: ["fineweb-edu"])
    max_docs_per_source: int = 10_000
    revisions: dict[str, str] = field(default_factory=dict)
    quality: bool = True
    minhash_threshold: float = 0.8
    minhash_num_perm: int = 128
    minhash_bands: int = 16
    contamination_benchmarks: list[str] = field(default_factory=lambda: ["gsm8k-test", "math-500"])
    contamination_ngram: int = 13
    val_fraction: float = 0.01
    seed: int = 0
    tokenizer_path: str | None = None  # BPE tokenizer.json; trained on train split if absent
    vocab_size: int = 32768
    out_dir: str = "datasets/processed/orion-corpus"
    allow_non_commercial: bool = False


@dataclass
class Doc:
    id: str
    source: str
    text: str


class CorpusPipeline:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.counts: dict[str, Any] = {}
        self.rejections: Counter[str] = Counter()

    # -- stages -------------------------------------------------------------------
    def check_licences(self) -> None:
        for name in self.cfg.sources:
            spec = SOURCES[name]
            if spec.role == "eval":
                raise ValueError(f"{name} is an evaluation set and cannot be used for training")
            if spec.commercial_use is False and not self.cfg.allow_non_commercial:
                raise ValueError(
                    f"{name} is licensed {spec.license}; set allow_non_commercial=true to use it"
                )

    def filter_quality(self, docs: Iterable[Doc]) -> Iterator[Doc]:
        qcfg = QualityConfig()
        for d in docs:
            d.text = normalize_text(d.text)
            reasons = quality_reasons(
                d.text, SOURCES[d.source].domain if d.source in SOURCES else "web", qcfg
            )
            if reasons and self.cfg.quality:
                self.rejections.update(f"quality:{r}" for r in reasons)
                continue
            yield d

    def exact_dedup(self, docs: Iterable[Doc]) -> list[Doc]:
        seen: set[str] = set()
        out = []
        for d in docs:
            h = hashlib.sha256(" ".join(d.text.lower().split()).encode()).hexdigest()
            if h in seen:
                self.rejections["exact_duplicate"] += 1
                continue
            seen.add(h)
            out.append(d)
        return out

    def near_dedup(self, docs: list[Doc]) -> list[Doc]:
        reps = near_duplicate_clusters(
            [d.text for d in docs],
            self.cfg.minhash_threshold,
            self.cfg.minhash_num_perm,
            self.cfg.minhash_bands,
        )
        keep = [d for i, d in enumerate(docs) if reps[i] == i]
        self.rejections["near_duplicate"] += len(docs) - len(keep)
        return keep

    def decontaminate(
        self, docs: list[Doc], index: ContaminationIndex | None
    ) -> tuple[list[Doc], dict[str, Any]]:
        if index is None or not index.items:
            return docs, {"checked": False}
        keep = []
        hits_per_bench: Counter[str] = Counter()
        for d in docs:
            hits = index.check(d.id, d.text)
            if hits:
                hits_per_bench.update({h.benchmark for h in hits})
                self.rejections["benchmark_contamination"] += 1
                continue
            keep.append(d)
        return keep, {"checked": True, "removed_docs_by_benchmark": dict(hits_per_bench)}

    # -- driver ----------------------------------------------------------------------
    def run(
        self,
        docs: Iterable[Doc] | None = None,
        benchmark_items: dict[str, list[tuple[str, str]]] | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> DatasetManifest:
        """``docs`` / ``benchmark_items`` may be injected (tests, local files); otherwise they
        are streamed from the Hugging Face Hub according to the config."""
        cfg = self.cfg
        self.check_licences()
        if docs is None:
            docs = (
                Doc(r["id"], r["source"], r["text"])
                for name in cfg.sources
                for r in stream_source(SOURCES[name], cfg.max_docs_per_source, cfg.revisions.get(name))
            )
        raw = list(docs)
        self.counts["raw"] = len(raw)
        kept = list(self.filter_quality(raw))
        self.counts["after_quality"] = len(kept)
        kept = self.exact_dedup(kept)
        self.counts["after_exact_dedup"] = len(kept)
        kept = self.near_dedup(kept)
        self.counts["after_near_dedup"] = len(kept)

        index = None
        if benchmark_items is None and cfg.contamination_benchmarks:
            benchmark_items = {
                b: [(r["id"], r["text"]) for r in stream_source(SOURCES[b])]
                for b in cfg.contamination_benchmarks
            }
        if benchmark_items:
            index = ContaminationIndex(n=cfg.contamination_ngram)
            for bench, items in benchmark_items.items():
                index.add_benchmark(bench, items)
        kept, contamination = self.decontaminate(kept, index)
        self.counts["after_decontamination"] = len(kept)

        rng = random.Random(cfg.seed)
        rng.shuffle(kept)
        n_val = max(1, int(len(kept) * cfg.val_fraction)) if len(kept) > 1 else 0
        splits = {"val": kept[:n_val], "train": kept[n_val:]}

        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if tokenizer is None:
            from orion.tokenizer.bpe import BPETokenizer

            if cfg.tokenizer_path and Path(cfg.tokenizer_path).exists():
                tokenizer = BPETokenizer.load(cfg.tokenizer_path)
            else:
                bpe = BPETokenizer.train((d.text for d in splits["train"]), cfg.vocab_size)
                bpe.save(out / "tokenizer.json")
                tokenizer = bpe
        eos = getattr(tokenizer, "eos_id", None) or getattr(tokenizer, "EOS", None)
        assert eos is not None, "tokenizer must expose eos_id or EOS"
        stats: dict[str, dict[str, Any]] = {}
        for split, split_docs in splits.items():
            ids_per_doc = [tokenizer.encode(d.text, add_eos=True) for d in split_docs]
            flat = [t for doc_ids in ids_per_doc for t in doc_ids]
            write_shard(out / f"{split}_000", flat, int(eos), tokenizer.vocab_size)
            stats[split] = token_statistics(
                ids_per_doc, tokenizer.vocab_size, sum(len(d.text) for d in split_docs)
            )
            stats[split]["docs_per_source"] = dict(Counter(d.source for d in split_docs))

        manifest = DatasetManifest(
            name=cfg.name,
            pipeline_config=asdict(cfg),
            sources=[
                {**asdict(SOURCES[s]), "revision": cfg.revisions.get(s)} if s in SOURCES else {"name": s}
                for s in cfg.sources
            ],
            stage_counts={**self.counts, "rejections": dict(self.rejections), "contamination": contamination},
            statistics=stats,
        )
        manifest.add_shards(out)
        manifest.save(out)
        return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    args = p.parse_args()
    cfg = PipelineConfig(**yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    m = CorpusPipeline(cfg).run()
    print(json.dumps({"version": m.version, "stage_counts": m.stage_counts}, indent=2, default=str))


if __name__ == "__main__":
    main()

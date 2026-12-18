# Data pipeline

`python -m orion.data.pipeline --config configs/data/math_web_small.yaml`

stream → normalise → quality filter → exact dedup → MinHash near-dedup → benchmark
decontamination → shuffle/split → BPE (fit on train only) → uint16 shards → statistics →
versioned manifest.

## Sources and licences (`orion/data/sources.py`)

| Source | HF id | Role | Licence | Commercial use | Checked |
|---|---|---|---|---|---|
| FineWeb-Edu | HuggingFaceFW/fineweb-edu (sample-10BT) | pretrain | ODC-By 1.0 + CC ToU | yes | from memory — verify |
| OpenWebMath | open-web-math/open-web-math | pretrain | ODC-By 1.0 + CC ToU | yes | from memory — verify |
| NuminaMath-CoT | AI-MO/NuminaMath-CoT | SFT | **CC BY-NC 4.0** | **no** | verified on the dataset card, 2026-12-12 |
| GSM8K train | openai/gsm8k | SFT | MIT | yes | from memory — verify |
| The Stack smol | bigcode/the-stack-smol | pretrain (code) | per-file permissive + Stack ToU | check | from memory — verify |
| MBPP train | google-research-datasets/mbpp | SFT (code) | CC BY 4.0 | yes | from memory — verify |
| GSM8K test, MATH-500, HumanEval, MBPP test, ARC-Challenge | — | **eval only** | MIT / MIT / MIT / CC BY 4.0 / CC BY-SA 4.0 | — | from memory — verify |

The pipeline refuses evaluation sets as training sources and refuses non-commercial sources
unless `allow_non_commercial: true` is set explicitly. NuminaMath-CoT being NC matters if
ORION weights are ever used commercially.

## Stages

* **Quality** (`quality.py`): Gopher-style heuristics with a reason per rejection; math-aware
  (LaTeX tokens count as valid words; stop-word rule disabled), code-specific checks (long
  lines, alphanumeric fraction, auto-generated headers).
* **Exact dedup**: SHA-256 of whitespace-normalised lowercase text.
* **Near dedup** (`minhash.py`): word 5-gram shingles, 128 permutations (a·x + b mod 2³¹−1),
  16 bands × 8 rows (S-curve threshold ≈ 0.71), candidates confirmed with estimated Jaccard
  ≥ 0.8, union-find keeps the earliest document. O(N) memory; for > ~10⁶ documents shard by
  hash prefix or use `datatrove`.
* **Decontamination** (`contamination.py`): 13-gram overlap index of benchmark test items
  (GSM8K, MATH-500 by default) + exact substring check for short items. Also usable as a
  report on any corpus (`ContaminationIndex.report`) and by the evaluation runner
  (`exclude_ids`).
* **Statistics** (`stats.py`): token counts, length percentiles, unigram entropy, vocabulary
  coverage, chars/token, top tokens, documents per source.
* **Versioning** (`versioning.py`): version id = hash(config, sources + revisions, shard
  hashes); `verify_manifest(dir)` detects any modified or missing shard (tested).
* **Curriculum** (`curriculum.py`): `MixtureSchedule` (staged or interpolated source weights
  by training progress), `MixtureShardDataset` (plugs into the trainer via `mixture:`), and
  `difficulty_curriculum` for SFT. A curriculum must be compared against a constant mixture
  with the same per-source token totals.

## Compute notes

Everything is streaming and single-process; MinHash on 100k documents is minutes on a laptop
CPU. BPE training on 32k vocab over ~1 GB of text takes minutes with the Rust trainer.

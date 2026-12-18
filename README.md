# ORION AI

**ORION** is an applied-research project on reasoning language models, with two tracks:

1. **From scratch** — a small (10–50M parameter) decoder-only Transformer implemented
   and trained from scratch in PyTorch, to study each architectural component.
2. **Post-training** — improving the reasoning of an open 0.5–3B model with SFT,
   LoRA/QLoRA, DPO and RL with verifiable rewards (GRPO), evaluated on GSM8K,
   MATH-500, ARC-Challenge, HumanEval and MBPP.

> Current version: **V0.1 — neural engine foundation**, plus the **V2 research platform**, included in this repository (architecture V2 with MoE and HF/Llama export, optimised
> training with DDP and recovery, data pipeline, evaluation lab, reasoning engine, GRPO/RLVR).
> V2 docs: [`docs/V2_ARCHITECTURE.md`](docs/V2_ARCHITECTURE.md),
> [`docs/TRAINING_V2.md`](docs/TRAINING_V2.md), [`docs/DATA_PIPELINE.md`](docs/DATA_PIPELINE.md),
> [`docs/EVALUATION.md`](docs/EVALUATION.md), [`docs/RL_AND_REASONING.md`](docs/RL_AND_REASONING.md).
> See
> [`docs/SPEC_V0.1.md`](docs/SPEC_V0.1.md), [`ROADMAP.md`](ROADMAP.md) and
> [`PROJECT_STATE.md`](PROJECT_STATE.md) (decisions, measured results, known issues).

## What is implemented (V0.1)

| Component | File | Tests |
|---|---|---|
| RMSNorm | `src/orion/model/norm.py` | `tests/test_norm.py` |
| Rotary positional embeddings | `src/orion/model/rope.py` | `tests/test_rope.py` |
| Causal Grouped-Query Attention (MHA/GQA/MQA) | `src/orion/model/attention.py` | `tests/test_attention.py` |
| SwiGLU FFN | `src/orion/model/mlp.py` | via model tests |
| Static KV cache | `src/orion/model/kv_cache.py` | `tests/test_kv_cache.py` |
| Decoder-only Transformer | `src/orion/model/transformer.py` | `tests/test_model.py` |
| KV-cached generation (greedy / temperature / top-k) | `src/orion/inference/generate.py` | `tests/test_kv_cache.py` |
| Byte-level tokenizer (baseline) | `src/orion/tokenizer/byte_tokenizer.py` | `tests/test_data_tokenizer.py` |
| Synthetic arithmetic data, leak-free split | `src/orion/data/synthetic.py` | `tests/test_data_tokenizer.py` |
| CPU smoke training | `src/orion/training/smoke.py` | `tests/test_smoke_training.py` |

Mathematical background for every component: [`docs/architecture.md`](docs/architecture.md).

## Installation

Requires Python ≥ 3.10 for the core library, and ≥ 3.11 for the `studio` extras (the `tinker` dependency).

```bash
git clone <your-repo-url> orion-ai && cd orion-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# CPU-only PyTorch (small download, recommended for development)
pip install torch --index-url https://download.pytorch.org/whl/cpu
# or, with an NVIDIA GPU, follow https://pytorch.org/get-started/locally/

pip install -e ".[dev]"
```

## V2 quick start

```bash
pip install -e ".[dev]"                                   # adds datasets, tokenizers, transformers, sympy
python -m orion.data.pipeline --config configs/data/math_web_small.yaml       # needs HF Hub access
python -m orion.training.trainer --config configs/train/pretrain_v2_20m_t4.yaml --max-steps 50
torchrun --standalone --nproc_per_node=2 -m orion.training.trainer --config configs/train/pretrain_v2_100m_ddp.yaml
python benchmarks/bench_training.py --device cuda --batch-size 32 --steps 20   # vs original notebook model
python scripts/exp_arithmetic_reasoning.py --out experiments/arith_v1          # CPU, ~30 min
```

## Running

```bash
# Unit tests (178 passed, 1 skipped: the gloo DDP test runs on Linux only)
pytest

# Lint + type checks
ruff check src tests benchmarks
ruff format --check src tests benchmarks
mypy

# CPU smoke training (orion-tiny, 300 steps, ≈ 10 s on a 4-core CPU)
python -m orion.training.smoke --config configs/train/smoke_cpu.yaml
# outputs: experiments/smoke_cpu/{metrics.jsonl, summary.json, checkpoint.pt}

# Parameter counts, KV-cache memory and CPU train throughput per config
python benchmarks/model_report.py --throughput
```

With Docker:

```bash
docker build -t orion-ai .
docker run --rm orion-ai                       # runs the test suite
docker run --rm orion-ai python -m orion.training.smoke
```

### Google Colab / Kaggle

```python
!git clone <your-repo-url> orion-ai
%cd orion-ai
!pip install -e ".[dev]" -q        # torch is preinstalled with CUDA
!pytest -q
```

## Model configurations

| Config | Params | Layers | d_model | Heads (q/kv) | Context | Target |
|---|---|---|---|---|---|---|
| `orion-tiny` | 0.12M | 2 | 64 | 4/2 | 128 | CPU / CI |
| `orion-10m` | 10.1M | 8 | 256 | 4/2 | 1024 | Colab / Kaggle T4 |
| `orion-25m` | 25.2M | 12 | 384 | 6/2 | 1024 | Kaggle / single GPU |
| `orion-50m` | 47.9M | 14 | 512 | 8/2 | 2048 | Cloud GPU |

The GPU configs assume a 16 384-token BPE vocabulary (planned for V0.2).

## Repository layout

```
src/orion/
  model/          Transformer components (V0.1)
  tokenizer/      Byte-level baseline; BPE in V0.2
  data/           Datasets, cleaning, dedup, splits
  training/       Pre-training / SFT loops
  reinforcement/  DPO, GRPO, RLVR (planned)
  rewards/        Verifiable rewards: SymPy, code execution (planned)
  evaluation/     Benchmarks and metrics (planned)
  inference/      Generation, KV cache usage
  optimization/   Quantisation, kernels (planned)
configs/          model/ and train/ YAML configs
benchmarks/       Micro-benchmarks and reports
experiments/      Run outputs (git-ignored except READMEs)
datasets/  notebooks/  api/  docs/  tests/
```

## Scientific integrity

All numbers reported in this repository come from runs that were actually executed;
each one is logged in `PROJECT_STATE.md` with its command, hardware and software
versions. Test sets are never used for training or model selection.

## Known issues

- `mypy --strict` passes on the V0.1 core but still reports about 28 findings in the V2/studio modules
  (mostly untyped `transformers`/`torch` APIs). The type-check CI step is non-blocking until they are fixed.

## Author

Mohamed Khalil Nejjari. The project was developed with AI coding assistants (ChatGPT, Claude, Codex);
roles and decisions are recorded in [`PROJECT_STATE.md`](PROJECT_STATE.md).

## License

MIT — see [`LICENSE`](LICENSE).


## ORION Research Studio

Model registry, inference API and training dashboard: see [docs/STUDIO.md](docs/STUDIO.md).

```bash
pip install -e ".[studio]"
orion-studio ingest && orion-studio serve   # http://127.0.0.1:8000/studio
```

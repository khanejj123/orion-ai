# ORION AI — PROJECT_STATE

Shared reference between the human lead, Claude and ChatGPT.
Rule: **only results from runs that were actually executed are recorded here**,
with the command and environment needed to reproduce them.

Last update: 2026-12-12 — V0.1 on `main`; V2 research platform on branch `review/training-optimization`.

Roles (per the project lead): ChatGPT = original architecture, research strategy, training notebooks;
Claude = audit, optimisation, advanced research modules; Codex = repository integration, API, frontend,
testing, deployment. The three original notebooks are preserved byte-for-byte in `notebooks/original/`
(sha256 recorded in section 7) and are not modified on this branch.

## 1. Technical decisions

| # | Decision | Reason | Revisit when |
|---|---|---|---|
| D1 | Decoder-only, pre-norm, no biases, tied embeddings | Llama-style baseline; tying saves 4–8M params at our scale | Ablation in V0.3 |
| D2 | RMSNorm (eps 1e-6, fp32 statistics) | Cheaper than LayerNorm, stable under bf16 | — |
| D3 | RoPE θ=10 000, split-half pairing (HF Llama convention) | Relative positions, no params, HF-compatible layout | Long-context work (NTK/YaRN) |
| D4 | GQA with `n_kv_heads=2` in all GPU configs, head_dim 64 | 2–4× smaller KV cache, quality close to MHA | GQA vs MHA vs MQA ablation (V0.3) |
| D5 | PyTorch SDPA; `is_causal` without cache, explicit offset mask with cache | Fused kernels on GPU; SDPA's `is_causal` is top-left aligned, wrong for chunked prefill | — |
| D6 | SwiGLU, hidden = 8/3·d rounded to 64 | Param parity with 4d GELU MLP, better loss/FLOP in literature | SwiGLU vs GELU ablation |
| D7 | Init N(0, 0.02), residual outputs scaled by 1/√(2L) | GPT-2 practice; verified initial loss ≈ ln V | — |
| D8 | Static pre-allocated KV cache | No realloc in decode loop, compile-friendly | Ragged batching / paged cache for serving |
| D9 | Byte-level tokenizer in V0.1, BPE 16k planned in V0.2 | Zero-training, lossless baseline; lets us test the pipeline first | V0.2 |
| D10 | Synthetic arithmetic corpus for smoke tests, split on unique problems | Hermetic CI, leak-free split by construction | V0.2 real data |
| D11 | Config sizes: 10.1M / 25.2M / 47.9M, depth-leaning | Fit 10–50M budget; depth-over-width hypothesis to be tested | V0.3 |
| D12 | Tooling: setuptools + `src/` layout, ruff, mypy --strict, pytest, GitHub Actions (CPU) | Standard, light | — |

## 2. Features done

- [x] `OrionConfig` (validation, YAML loading, derived FFN width).
- [x] RMSNorm, RoPE, causal GQA (MHA/GQA/MQA), SwiGLU, pre-norm decoder block.
- [x] `OrionTransformer` with tied embeddings, scaled init, loss with `ignore_index`, FLOPs estimate.
- [x] Static KV cache + KV-cached generation (greedy / temperature / top-k, EOS stop).
- [x] Byte-level tokenizer; synthetic arithmetic data; token-stream batching.
- [x] CPU smoke training (AdamW, warmup+cosine, clipping, eval, checkpoint, metrics JSONL).
- [x] 44 unit tests; ruff + mypy --strict clean.
- [x] `benchmarks/model_report.py` (params, KV memory, CPU throughput).
- [x] README, SPEC_V0.1, architecture math notes, ROADMAP, Dockerfile, CI workflow, MIT licence.

## 3. Experiments and measured results

Environment for all V0.1 runs: Linux container, 4 vCPU Intel Xeon @ 2.30 GHz, 15 GB RAM,
no GPU, Python 3.13, PyTorch 2.15.0 (PyPI wheel), fp32.

### E1 — Unit tests (2026-12-12)
`pytest -q` → **44 passed** in 4.4–6.8 s. `ruff check` clean, `mypy` (strict) clean on 24 files.

### E2 — CPU smoke training (2026-12-12)
Command: `python -m orion.training.smoke --config configs/train/smoke_cpu.yaml`
Model `orion-tiny` (115 264 params), byte tokenizer, synthetic arithmetic
(18 000 train / 2 000 val unique problems → 190 802 / 21 142 tokens), batch 16 × 128,
300 steps (614 400 tokens), seed 1337.

| step | train loss | val loss | val ppl |
|---|---|---|---|
| 0 | — | 5.530 (ln 260 = 5.561) | 252 |
| 100 | 1.727 | 1.726 | 5.62 |
| 200 | 1.584 | 1.581 | 4.86 |
| 300 | 1.559 | 1.564 | 4.78 |

Wall time 6.4 s, **≈ 96 k tokens/s** (CPU, training). Greedy completion of
`"12+7="` → `"12+7=10"` (**wrong**; expected for a 0.1M model after 6 s, the run
validates the pipeline, not arithmetic skill). Val ≈ train loss: no overfitting at
this budget. Note: much of the remaining loss is irreducible (operands are random),
so loss alone is not a reasoning metric; exact-match accuracy will be added in V0.4.

### E3 — Model size / KV memory / CPU throughput (2026-12-12)
Command: `python benchmarks/model_report.py --throughput` (B=8, T=256, fp32, AdamW, 5 timed steps after 1 warm-up)

| config | params | non-emb params | KV cache fp16 @ max ctx, B=1 | CPU train tok/s |
|---|---|---|---|---|
| orion-tiny | 0.12M | 0.10M | 0.03 MiB (ctx 128) | 22 916 |
| orion-10m | 10.10M | 5.90M | 4.0 MiB (ctx 1024) | 3 232 |
| orion-25m | 25.18M | 18.88M | 6.0 MiB (ctx 1024) | 1 762 |
| orion-50m | 47.86M | 39.47M | 14.0 MiB (ctx 2048) | 881 |

Implication: CPU is fine for tests, but even orion-10m at ~3.2k tok/s would need
~17 h per 0.2B tokens → real pre-training must run on GPU (Colab/Kaggle/cloud).
Single measurement, no repeat: treat as order of magnitude.

## 4. Bugs / issues identified

| # | Issue | Status |
|---|---|---|
| B1 | First draft of 10M/25M/50M configs was off-budget (14.1M / 28.3M / 51.9M) | Fixed; budget now enforced by `test_shipped_configs_param_budget` |
| B2 | mypy strict: untyped lists in optimizer builder; `Any` returns from `nn.Module.__call__` | Fixed annotations; `warn_return_any=false` (PyTorch typing limitation) |
| L1 | `repeat_kv` materialises expanded K/V before SDPA (extra memory at long context) | Open — try SDPA `enable_gqa=True` / FlexAttention in V0.3, keep current path as test oracle |
| L2 | With a KV cache and q_len>1, a dense boolean mask is built each forward | Open — acceptable for V0.1; revisit with FlexAttention |
| L3 | KV cache assumes equal-length sequences in a batch (no left padding) | Open — needed for batched eval in V0.4 |
| L4 | No GPU / bf16 / `torch.compile` run yet; CI workflow written but not yet run on GitHub | Open — no repository configured yet |
| L5 | `set_seed` uses `use_deterministic_algorithms(warn_only=True)`; GPU determinism not verified | Open |

## 5. Next steps

1. Create / connect the GitHub repository, push V0.1, confirm CI green on GitHub.
2. V0.2: implement byte-level BPE trainer from scratch with tests; compare with HF `tokenizers`.
3. V0.2: data pipeline (HF Datasets, cleaning, dedup, contamination check, sharded tokens).
4. V0.3: GPU training loop (bf16, grad accumulation, compile, resume) + MLflow/W&B; first orion-10m run on Colab/Kaggle.
5. Decide experiment-tracking tool (MLflow local vs W&B free tier).


---

## 6. V2 research platform (branch `review/training-optimization`, 2026-12-12)

### 6.1 Decisions

| # | Decision | Reason |
|---|---|---|
| V1 | Extend the V0.1 model in place (all V2 options default to V0.1 behaviour) | One code path; V0.1 tests keep guarding regressions |
| V2 | Precision chosen from compute capability (bf16 only on sm80+), never from `is_bf16_supported()` | that call can report emulated bf16 on T4; fp16 + GradScaler there |
| V3 | Stateless batch sampling f(seed, step, micro, rank) | exact resume without data-loader state; DDP ranks get disjoint streams |
| V4 | Atomic checkpoints + newest-valid fallback | Kaggle/Colab sessions die mid-write |
| V5 | 32k byte-level BPE with individual digit splitting for V2 | consistent number tokenisation; one tokenizer for the whole family |
| V6 | Dense V2 configs 22.0M / 100.7M / 299.4M; MoE 128.5M total / 50.7M active | exact counts asserted in tests |
| V7 | Llama export for dense models | unlocks vLLM / TRL / PEFT without custom kernels |
| V8 | Format reward = 0 by default, single answer marker enforced | closes the two most common RLVR exploits |
| V9 | NuminaMath-CoT flagged non-commercial (CC BY-NC 4.0, verified on its card) | pipeline refuses NC sources unless explicitly allowed |
| V10 | No paid call in code; Tinker helpers require `ORION_ALLOW_PAID_RUN=1` + token budgets | user rule: no unrestricted paid experiments |

### 6.2 Files added / modified

* Model: `model/{config,attention,rope,transformer}.py` (modified), `model/moe.py`, `model/params.py`, `hf/modeling_orion.py` (new).
* Training: `training/trainer.py`, `training/checkpoint.py`, `training/monitor.py`, `optimization/hardware.py` (new).
* Data: `data/{sources,quality,minhash,contamination,stats,versioning,curriculum,pipeline,shards,batching}.py`, `tokenizer/bpe.py` (new); `data/synthetic.py` (ops parameter).
* Evaluation: `evaluation/{metrics,tasks,runner,generators}.py` (new).
* Reasoning: `reasoning/{answer_extraction,math_verify,code_sandbox,strategies,tree_search}.py` (new).
* RL: `reinforcement/{grpo,local_grpo,hacking,tinker_backend}.py`, `rewards/math_rewards.py` (new).
* Configs: `configs/model/orion-v2-{20m,100m,300m,moe-a50m}.yaml`, `configs/train/pretrain_v2_*.yaml`, `configs/data/math_web_small.yaml`.
* Benchmarks / scripts: `benchmarks/original_nb01.py` (verbatim notebook-01 model), `benchmarks/bench_training.py`, `scripts/exp_arithmetic_reasoning.py`.
* Docs: `docs/V2_ARCHITECTURE.md`, `docs/TRAINING_V2.md`, `docs/DATA_PIPELINE.md`, `docs/EVALUATION.md`, `docs/RL_AND_REASONING.md`.
* Original notebooks copied unchanged: `notebooks/original/ORION_0{1,2,3}_*.ipynb`
  (sha256 2ae73644…, 18d1e90e…, 31aabfbc…).

### 6.3 Tests (executed 2026-12-12, CPU container, PyTorch 2.15.0, transformers 5.27.1, tokenizers 0.23.3, sympy 1.14.0, tinker SDK 0.43.0)

`pytest -q` → **147 passed** (the full suite took 5 min 26 s while an experiment shared the CPU).
`ruff check` / `ruff format --check` clean; `mypy --strict` clean on 58 files.
Notable checks: MoE == naive per-token routing; packed loss == separate documents; grad
checkpointing gradients == baseline; native GQA == repeat GQA; Llama export logits equal
(θ = 1e4 and 5e5, linear scaling, MQA, tied/untied) and identical greedy generations; HF
save/load round-trip (dense + MoE); resumed training bit-identical to uninterrupted training;
corrupted checkpoint skipped; 2-process DDP (gloo) keeps ranks identical; MinHash Jaccard
estimate within 0.1; decontamination finds a planted GSM8K question; SymPy verifier on 18
equivalent / non-equivalent cases; sandbox pass/fail/timeout/memory-limit; pass@k equals the
combinatorial definition; GRPO gradient == PG gradient on-policy; clipped tokens get zero
gradient; local GRPO raises toy-task accuracy by > 0.1 for both objectives.

### 6.4 Experiments (all real, CPU: 4 vCPU Xeon 2.3 GHz, fp32)

**E4 — Training-step benchmark vs original notebook-01 model** (`benchmarks/bench_training.py --device cpu --batch-size 8 --steps 7`, 3 runs, median step of 7):

| variant | run 1 tok/s | run 2 | run 3 |
|---|---|---|---|
| original_nb01 | 3,365 | 4,222 | 4,511 |
| orion_v2 (repeat-kv GQA) | 3,474 | 4,567 | 4,183 |
| orion_v2 (native SDPA GQA) | 3,934 | 4,508 | 4,443 |
| orion_v2 + grad checkpointing | 2,823 | 3,820 | 3,851 |

Conclusion: on CPU the V2 model is as fast as the original within run-to-run noise (±10%);
gradient checkpointing costs 10–16%. **No GPU numbers exist yet**; the optimisations that
matter on GPU (bf16/fp16 selection, Flash kernel availability, fused AdamW, compile, memory)
must be measured on Kaggle/Colab with the same script before any claim.

**E5 — Inference-time strategies on held-out arithmetic** (`scripts/exp_arithmetic_reasoning.py --pretrain-steps 4000 --n-test 500 --k 8`).
Model: ORION 771,712 params (d 128, 4 layers, 4/2 heads), byte tokenizer, pre-trained 4,000
steps × 2,048 tokens = 8.2M tokens on 17,500 unique `a±b=c` problems (operands 0–99), 10.4 min,
~35k tok/s; best val loss 1.195. 500 test problems disjoint from training and RL pools by
construction.

| strategy | accuracy | 95% CI | samples / question | McNemar vs greedy |
|---|---|---|---|---|
| greedy | 3.4% | [2.1, 5.4] | 1 | — |
| self-consistency@8 (T 0.8) | 3.2% | [2.0, 5.1] | 8 | 15 fixed / 16 broken, p = 1.0 |
| best-of-8 by mean log-prob | 3.4% | [2.1, 5.4] | 8 | 12 / 12, p = 1.0 |
| adaptive SC (≤ 8) | 1.6% | [0.8, 3.1] | 7.98 | 6 / 15, p = 0.08 |
| pass@8 (oracle verifier, upper bound) | 16.6% | — | 8 | — |
| pass@1 sampled at T 0.8 | 2.5% | — | — | — |

Interpretation: with a model this weak, sampling-based selection does **not** improve accuracy;
errors are spread, and no selector without an oracle recovers the 16.6% pass@8 headroom.
Adaptive SC almost never stopped early (low agreement), so it saved nothing here. These
methods must be re-measured on a competent model (e.g. Qwen2.5-0.5B on GSM8K) before drawing
conclusions.

**E6 — RLVR variants from the E5 checkpoint** (same script; 40 steps × 16 prompts × 8 samples,
lr 2e-5, ~17.3k rollout tokens each, RL pool of 2,000 problems disjoint from test):

| variant | held-out greedy acc | 95% CI | McNemar vs base (3.4%) | wall time |
|---|---|---|---|---|
| PG (simplified, 1 epoch, no clip) | 5.0% | [3.4, 7.3] | 17 fixed / 9 broken, p = 0.17 | 14.6 s |
| GRPO (clip 0.2/0.28, 2 epochs) | 4.8% | [3.2, 7.0] | 20 / 13, p = 0.30 | 21.8 s |
| GRPO + KL β = 0.05 | 4.0% | [2.6, 6.1] | 14 / 11, p = 0.69 | 22.8 s |

Interpretation: no variant is significantly better than the base model or than another. The
monitor raised `low_signal` on most steps: 62–88% of groups had identical (all-zero) rewards,
so most prompts produced no gradient. This is the expected failure mode of RLVR when base
accuracy is ~3%: RL needs prompts the model solves *sometimes*. The k3 KL estimate was noisy
(0.002–1.34 per step). Next: filter RL prompts by difficulty (pass rate between 10% and 90%) and
start from a stronger base.

### 6.5 Limitations / open issues (V2)

| # | Issue | Status |
|---|---|---|
| L6 | No GPU run of any V2 component yet (bf16/fp16 paths, Flash kernels, NCCL DDP, compile) | open — run `bench_training.py` and a 50-step trainer smoke test on Kaggle/Colab |
| L7 | Data pipeline never run against the real HF Hub here (huggingface.co is blocked in this container); tested with injected documents only | open |
| L8 | Licences marked "from memory - verify" in `data/sources.py` must be checked on the dataset cards | open |
| L9 | MoE uses a per-expert Python loop (dropless); fine for ≤ 16 experts, slow at scale | open — grouped GEMM later |
| L10 | `OrionForCausalLM` has no HF KV-cache integration and no padded batches | open — use the Llama export for serving |
| L11 | Code sandbox is not a security boundary (no network / syscall isolation) | documented — use a container for RL on code |
| L12 | Tinker semantics of sampler log-probs at temperature ≠ 1 not confirmed (audit item T4) | open — verify in docs or sample at T = 1 |
| L13 | ARC evaluated generatively only; log-likelihood scoring not implemented | open |
| L14 | `math_verify` timeout uses SIGALRM (main thread only); in worker threads only cheap checks run | documented |

### 6.6 Next steps (proposed)

1. Merge `review/training-optimization` after review (needs the GitHub repository).
2. On Kaggle/Colab: `bench_training.py --device cuda` (T4: fp16) and a 50-step
   `pretrain_v2_20m_t4.yaml` run to measure tokens/s, memory and ETA. No long run without approval.
3. Build `math-web-small` with the pipeline (HF access), record its manifest version here.
4. Baselines with the evaluation lab: Qwen2.5-0.5B-Instruct on GSM8K (≥ 500 items) and MATH-500,
   greedy vs SC@8, with paired statistics — then the notebook-02 QLoRA adapter on the same items.
5. RLVR on the 0.5B model with difficulty-filtered prompts; PG vs GRPO vs GRPO+KL at equal budget.


---

## 7. ORION Research Studio (branch `feature/research-studio`, 2026-12-13)

Registry + inference API + training dashboard: `src/orion/studio`, docs in `docs/STUDIO.md`.

### 7.1 Decisions

| # | Decision | Reason |
|---|---|---|
| S1 | Registry = pure function of result files (+ claims + experiment specs), rebuilt on refresh | no hidden state can drift from the files; nothing to fabricate |
| S2 | Every metric carries a provenance (`file` with sha256 / `computed` / `user_reported`) | user-reported numbers are shown but labelled and auto-verified against files |
| S3 | Plug-in ingestors and backends (decorator registries), Tinker models declared in YAML | adding a model / format / engine needs no core change |
| S4 | Notebook-01 architecture re-implemented as `arch/nb01.py` (interleaved RoPE), not the V2 model | V2 uses split-half RoPE: loading nb01 weights there would silently give wrong outputs |
| S5 | Tinker inference opt-in (`ORION_ALLOW_PAID_RUN=1` + key in env) and session budget with worst-case reservation | same rule as V10; the Studio never reads, stores or logs the key |
| S6 | Dashboard in vanilla JS (no CDN, no build) | works offline, nothing to supply-chain |

### 7.2 Status of the real models (from files actually present in this repository: none yet)

| Model | Status in the registry | What is needed |
|---|---|---|
| ORION from scratch (12.6M) | pending; 3 user-reported claims `unverified` | copy `/kaggle/working/orion_scratch` to `artifacts/scratch/orion_scratch/` |
| GPT-OSS-120B pilot | pending | copy Drive `ORION_TINKER`; checkpoint TTL = 7 days from the pilot |
| GPT-OSS-120B SFT / GRPO | pending | notebooks 03 / 04 running |
| Inkling-2-Mini SFT / GRPO / KD / OPD | pending | notebooks 05 / 06 not launched |

Checked by arithmetic only (not a verification of the run): default nb01 config → 12,587,904 params;
528,048,128 tokens = 64,459 optimizer steps × 8,192 tokens.

### 7.3 Tests (2026-12-13, CPU container, Python 3.13, PyTorch 2.15.0, fastapi 0.168, tinker 0.43.0, tml-renderers 0.5.2)

`pytest -q` → **163 passed** (147 existing + 16 Studio). `ruff check` / `ruff format` clean and
`mypy --strict` clean on `src/orion/studio`. Studio tests use synthetic fixtures in pytest's tmp dir only:
architecture equality with the verbatim notebook code; pending states with no files; claim
confirmation and mismatch; corrupt-file reporting; Tinker folder ingestion (checkpoints, TTL expiry,
curves, eval Wilson CI, ledger); API read/generate/score/chat; auth token; paid-call refusal; Tinker
backend with a fake SDK client (renderer round-trip, budget refusal before any call).

### 7.4 Comparative experiment (prepared, not launched)

Inkling-2-Mini re-checked on Tinker's pricing page on 2026-12-13 (free tier still listed, prices
unchanged). Spec `configs/studio/experiments/cmp_inkling2mini_vs_gptoss120b.yaml`; protocol matched to
notebooks 03/04 (notebook 05 defaults differed: rft_n 400 vs 500, GRPO 15 vs 40 steps, group 8 vs 16,
min_math_level 3 vs 4). Free tier: $0; paid id would need ≈ $45.81 (upper bound).

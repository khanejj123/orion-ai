# ORION AI — Roadmap

Each milestone ends with: tests green, measured results logged in `PROJECT_STATE.md`,
and an ablation or comparison where relevant. No result is claimed without a run.

## V0.1 — Neural engine foundation ✅
Decoder-only Transformer (RoPE, RMSNorm, SwiGLU, GQA, causal mask, KV cache),
configs 0.1M / 10M / 25M / 48M, unit tests, CPU smoke training, CI, Docker, docs.

## V2 platform (branch `review/training-optimization`) — code done, experiments pending
Architecture V2 (MoE, QK-norm, RoPE scaling, packing, HF/Llama export, 22M/101M/299M/MoE
configs), optimised trainer (AMP auto-detect, DDP, accumulation, checkpoint recovery,
profiling, MFU), data pipeline (streaming, quality, MinHash, decontamination, versioning,
curriculum, BPE), evaluation lab, reasoning engine, GRPO/RLVR + Tinker helpers.
Next: GPU benchmarks, first real corpus, first orion-v2-20m run, baseline evaluations.

## V0.2 — Tokenizer and data pipeline
- Byte-level BPE trainer (from scratch) + HF `tokenizers` cross-check; digit splitting.
- Dataset ingestion with HF Datasets (e.g. FineWeb-Edu sample, OpenWebMath, code subset).
- Cleaning, exact + MinHash near-dedup, train/val/test split, memory-mapped token shards.
- 13-gram contamination check against GSM8K / MATH-500 / ARC / HumanEval / MBPP test sets.

## V0.3 — Real pre-training (10M → 50M)
- bf16 autocast, gradient accumulation, `torch.compile`, checkpoint/resume.
- MLflow or W&B tracking; tokens/s, MFU, VRAM.
- Runs on Colab/Kaggle (10M, 25M) and cloud GPU (50M).
- Ablations: GQA vs MHA vs MQA, RoPE θ, depth vs width, SwiGLU vs GELU, tied vs untied.

## V0.4 — Evaluation harness
- Perplexity on held-out data; GSM8K, MATH-500 (SymPy-checked), ARC-Challenge,
  HumanEval / MBPP (sandboxed execution, unbiased pass@k estimator).
- Latency and tokens/s with and without KV cache.

## V0.5 — Post-training of an open 0.5–3B model
- Base model selection (e.g. Qwen / Llama / SmolLM families) by licence and resources.
- SFT, LoRA, QLoRA (PEFT + TRL); DPO.

## V0.6 — Reasoning with verifiable rewards
- Reward functions: SymPy answer equivalence, unit-test execution, format rewards.
- GRPO / RLVR with TRL; reward-hacking detection (length, format exploits, test tampering).
- Self-consistency, inference-time compute vs accuracy curves.

## V0.7 — Efficiency
- Knowledge distillation (large → ORION), INT8 / INT4 quantisation, Triton kernels.
- Experimental Mixture-of-Experts layer for the from-scratch model.

## V1.0 — Release
- FastAPI + vLLM inference service, interactive demo.
- Model Card, Dataset Card, reproducible experimental report, technical article (EN).
- Weights on the Hugging Face Hub.

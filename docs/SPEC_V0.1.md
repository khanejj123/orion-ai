# ORION AI — Technical Specification V0.1

Status: implemented (see `PROJECT_STATE.md` for measured results).
Scope: the **neural engine foundation**. No GUI, no API server, no RL yet.

## 1. Goals of V0.1

1. A correct, tested, readable decoder-only Transformer in pure PyTorch, with the
   modern LLM components used by Llama-family models: RoPE, RMSNorm, SwiGLU,
   Grouped-Query Attention, causal masking, KV cache.
2. A configuration system with a CPU config and three GPU-target configs in the
   10–50M parameter range.
3. A reproducible CPU smoke-training pipeline that exercises the full loop
   (data → model → loss → backward → AdamW → eval → checkpoint → generation).
4. A professional repository skeleton (packaging, CI, Docker, docs) on which the
   later milestones (BPE, real pre-training, SFT, DPO, GRPO/RLVR, evaluation) build.

Non-goals for V0.1: model quality, BPE tokenizer, real datasets, distributed
training, mixed precision, MoE, quantisation, serving.

## 2. Architecture

Decoder-only, pre-norm, no biases, tied input/output embeddings.

```
tokens ─► Embedding ─► [ DecoderBlock × L ] ─► RMSNorm ─► LM head (tied) ─► logits
DecoderBlock(x):  h = x + GQA(RMSNorm(x), RoPE, causal, KV cache)
                  y = h + SwiGLU(RMSNorm(h))
```

| Component | Choice | Rationale / trade-off |
|---|---|---|
| Normalisation | RMSNorm, pre-norm, eps=1e-6, stats in fp32 | Cheaper than LayerNorm (no mean, no bias), same quality in practice; pre-norm gives stable gradients without warmup tricks, at the cost of a slightly larger final-norm dependency. |
| Positions | RoPE, θ=10 000, split-half pairing (HF Llama convention) | Relative-position inductive bias, no learned params, extensible (NTK/YaRN scaling later). Split-half pairing keeps weight-compatibility with HF Llama layouts. |
| Attention | GQA (`n_kv_heads` divides `n_heads`), PyTorch SDPA | KV cache and K/V projections shrink by `n_heads / n_kv_heads`; quality close to MHA (Ainslie et al., 2023). SDPA dispatches to Flash / mem-efficient kernels on GPU. |
| Causal mask | `is_causal=True` without cache; explicit offset boolean mask with cache | SDPA's `is_causal` aligns top-left, which is wrong when queries are the *last* positions of a longer key sequence (chunked prefill). |
| FFN | SwiGLU, hidden = 8/3·d rounded to a multiple of 64 | Better loss per FLOP than GELU MLP (Shazeer, 2020); 3 matrices so hidden is reduced to keep parameter parity. |
| Embeddings | Tied | Saves V·d params (significant at 10–50M scale: 4–8M of the budget). |
| Init | N(0, 0.02); residual output projections N(0, 0.02/√(2L)) | Keeps residual-stream variance roughly depth-independent (GPT-2). Verified: initial loss ≈ ln V. |
| KV cache | Static, pre-allocated `(B, Hkv, Tmax, D)` per layer | No re-allocation during decoding, `torch.compile`/CUDA-graph friendly. Ragged batches not supported yet. |
| Dropout | 0 by default | Single-epoch pre-training rarely benefits; kept configurable for SFT. |

## 3. Configurations

| Name | d_model | L | heads q/kv | head_dim | ffn | ctx | vocab | Params (measured) | Target hardware |
|---|---|---|---|---|---|---|---|---|---|
| orion-tiny | 64 | 2 | 4/2 | 16 | 192 | 128 | 260 (bytes) | 0.12M | CPU, unit tests, CI |
| orion-10m | 256 | 8 | 4/2 | 64 | 704 | 1024 | 16 384 (BPE, V0.2) | 10.10M | Colab / Kaggle T4 |
| orion-25m | 384 | 12 | 6/2 | 64 | 1024 | 1024 | 16 384 | 25.18M | Kaggle T4×2 / P100 |
| orion-50m | 512 | 14 | 8/2 | 64 | 1408 | 2048 | 16 384 | 47.86M | Cloud GPU (L4/A10/A100) |

Head dimension is fixed at 64 for the GPU configs (good kernel efficiency, standard
RoPE frequency coverage). Depth grows faster than width at this scale, following
results that small models benefit from depth (e.g. MobileLLM, 2024) — this is a
hypothesis to test via ablation, not an assumption.

Compute budget rule of thumb (Chinchilla, ~20 tokens/param): 10M → ~0.2B tokens,
50M → ~1B tokens. Training FLOPs ≈ 6·N·D + attention term (see
`OrionTransformer.flops_per_token`).

## 4. Tokenizer

V0.1 uses a **byte-level tokenizer** (256 bytes + `<pad> <bos> <eos> <unk>`): lossless,
zero training, deterministic. It is a baseline only; V0.2 introduces a trained
byte-level BPE (vocab 16 384) with digit splitting (each digit its own token),
which matters for arithmetic reasoning.

## 5. Data (V0.1)

Synthetic arithmetic corpus (`a op b = c`, op ∈ {+, −, ×}, operands 0–99), generated
deterministically from a seed. The train/validation split is done on **unique
problem strings** before tokenisation, so the two sets are disjoint by
construction (asserted at run time and in tests). No external dataset, so CI is
hermetic.

## 6. Training loop

AdamW (β=(0.9, 0.95), wd=0.1 on ≥2-D params only), linear warmup + cosine decay,
grad-norm clipping at 1.0, fp32 on CPU. Logs `train_loss`, `val_loss`, `lr`,
`grad_norm`, `tokens/s` to `metrics.jsonl`; writes `summary.json` and `checkpoint.pt`.

## 7. Verification strategy

Every component is checked against an independent property or oracle:

- RMSNorm: output RMS = 1, scale invariance, matches closed-form formula, dtype preserved.
- RoPE: norm preserving, identity at position 0, ⟨R_m q, R_n k⟩ depends only on m−n.
- Attention: matches an explicit softmax(QKᵀ/√d + M)V oracle; future tokens do not
  affect past outputs; GQA == MHA with duplicated K/V weights; MQA/GQA/MHA shapes.
- KV cache: token-by-token and chunked decoding reproduce full-sequence logits;
  cache memory scales with `n_kv_heads`; overflow raises; cached and uncached greedy
  generation are identical.
- Model: analytic parameter count, tied weights, initial loss ≈ ln V, all
  parameters receive finite non-zero gradients, can overfit a single batch,
  `ignore_index` masking.
- Pipeline: a 60-step run reduces validation loss by > 1 nat.

## 8. Acceptance criteria for V0.1

- [x] `pytest` green on CPU.
- [x] `ruff` and `mypy --strict` clean.
- [x] Smoke run completes on CPU, val loss decreases, artefacts written.
- [x] Shipped configs within their parameter budgets (tested).

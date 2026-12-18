# ORION V2 architecture

Status: implemented and unit-tested (`tests/test_v2_model.py`, `tests/test_hf_integration.py`).
No V2 model has been trained yet — every number below is a parameter count or a
test result, not a benchmark.

## 1. What changed since V0.1

| Feature | Config key(s) | Notes |
|---|---|---|
| Efficient GQA | `gqa_impl: repeat \| native` | `native` passes `enable_gqa=True` to SDPA (PyTorch ≥ 2.5) and avoids materialising repeated K/V. Numerically identical (tested). Kernel support varies by GPU: benchmark both. |
| KV cache | (always) | Static cache stores only `n_kv_heads` → memory ÷ `n_heads/n_kv_heads`. Works for dense and MoE (tested). |
| Long context | `rope_scaling: linear \| ntk`, `rope_scaling_factor`, `rope_theta` | Position interpolation (Chen et al. 2023) or NTK-aware base scaling; θ = 500 000 for the 100M/300M configs (Llama-3 practice) to keep low frequencies usable at 4k context. |
| QK-norm | `qk_norm: true` | RMSNorm on per-head q, k (OLMo-2 / Gemma practice): bounds attention logits, stabilises higher learning rates. |
| Sequence packing | `forward(..., position_ids, doc_ids)` | Block-diagonal causal mask + RoPE positions reset per document. Packed loss == loss of separate documents (tested exactly). |
| Sparse MoE (experimental) | `n_experts, n_experts_per_token, n_shared_experts, moe_ffn_hidden, moe_layer_interval, moe_aux_loss_coef, moe_z_loss_coef` | Dropless top-k routing, renormalised gates, Switch load-balancing loss + ST-MoE z-loss, optional DeepSeek-style shared experts. Matches a naive per-token reference implementation (tested). |
| Gradient checkpointing | `gradient_checkpointing: true` | Non-reentrant `torch.utils.checkpoint`; gradients identical to the non-checkpointed model (tested). |
| Exact parameter counts | `orion.model.count_parameters(cfg)` | Analytic total / active counts, asserted equal to `sum(p.numel())` for 5 variants. |
| Hugging Face | `orion.hf` | `OrionForCausalLM` (save/load/generate via Auto classes, dense + MoE) and `export_to_llama` (dense → `LlamaForCausalLM`, logits identical to 1e-4, incl. θ=500k and linear scaling). The Llama export is what makes vLLM / TRL / PEFT usable on ORION weights. |

## 2. Configurations (exact parameter counts)

Vocabulary 32 768 (byte-level BPE with digit splitting, `orion.tokenizer.bpe`), tied embeddings,
head dim 64. Counts are asserted in `tests/test_v2_model.py`.

| Config | d | L | heads q/kv | FFN | ctx | θ | Total params | Active / token | Embedding share |
|---|---|---|---|---|---|---|---|---|---|
| `orion-v2-20m` | 384 | 6 | 6/2 | 1024 | 2048 | 1e4 | **22,025,088** | 22,025,088 | 57% |
| `orion-v2-100m` | 768 | 12 | 12/4 | 2048 | 4096 | 5e5 | **100,684,032** | 100,684,032 | 25% |
| `orion-v2-300m` | 1024 | 24 | 16/4 | 2752 | 4096 | 5e5 | **299,421,696** | 299,421,696 | 11% |
| `orion-v2-moe-a50m` | 512 | 12 | 8/2 | 8×704 experts, top-2 | 4096 | 5e5 | **128,514,048** | **50,657,280** | 13% (of total) |

Trade-offs:
* At 20M, a 32k vocabulary costs 57% of the parameters. That is the price of sharing one
  tokenizer across the family (comparable losses, transferable data pipeline). The 10M V0.1
  config (16k vocab) remains available for embedding-light experiments.
* KV heads: 2 for 20M (small d), 4 for 100M/300M — a GQA ratio of 3–4 keeps quality close
  to MHA (Ainslie et al. 2023) while dividing the KV cache by 3–4.
* The MoE config must be compared against a dense model with the **same active parameters**
  (~50M) at the same training FLOPs, and against a dense model with the same total
  parameters at the same memory. Claims of MoE gains require both comparisons.

## 3. Mathematics of the new parts

**Linear RoPE scaling.** ω_i → ω_i / s: position m behaves as m/s, so a context of s·T_train
maps into the angle range seen during training. Requires fine-tuning at the new length.

**NTK-aware scaling.** θ' = θ · s^{D/(D−2)}. The highest frequency (i = 0) is unchanged
(local order preserved) and the lowest (i = D/2 − 1) is divided by exactly s (tested).

**MoE routing.** p = softmax(W_r x) ∈ ℝ^E, T = top-k(p), y = Σ_{e∈T} (p_e / Σ_{T} p) E_e(x) + Σ_s S_s(x).
Load-balancing loss L_lb = E · Σ_e f_e P_e with f_e the fraction of the N·k assignments routed
to e and P_e the mean router probability; L_lb = 1 at uniform routing (tested), larger when
imbalanced. Router z-loss L_z = mean(logsumexp(W_r x)²). Total loss = CE + α L_lb + β L_z.

**Active parameters.** N_active = N_total − Σ_{MoE layers} (E − k) · 3 d f_e. Training FLOPs
per token ≈ 6 · N_active(non-embedding + LM head) + 12 · L · d · T.

**Packing mask.** M_ij = [j ≤ i] ∧ [doc_i = doc_j]. Note: an explicit mask disables the
FlashAttention kernel in SDPA (memory-efficient kernel is used instead); packing without
the mask (plain EOS separators, GPT-style) keeps Flash but lets documents attend to each
other. Both modes are available (`packing_mask` in the trainer).

## 4. Hugging Face usage

```python
from orion.hf import OrionForCausalLM, export_to_llama, register_auto_classes
hf = OrionForCausalLM.from_orion(model); hf.save_pretrained("out/orion-v2-20m")
register_auto_classes(); AutoModelForCausalLM.from_pretrained("out/orion-v2-20m")
llama = export_to_llama(model); llama.save_pretrained("out/orion-v2-20m-llama")  # vLLM-ready
```

Limitations: `OrionForCausalLM` has no HF cache integration (generation recomputes the
prefix; use `orion.inference.generate` or the Llama export for speed) and rejects padded
batches. MoE models cannot be exported to Llama.

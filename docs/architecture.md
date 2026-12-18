# ORION architecture — mathematical notes

Notation: batch B, sequence length T, model width d, query heads H, key/value
heads H_kv, head dim D = d/H, vocabulary V, layers L.

## 1. Token embedding and tied output head

x₀ = E[tokens] with E ∈ ℝ^{V×d}. Logits are z = RMSNorm(x_L) Eᵀ (weight tying).
Training objective: mean next-token cross-entropy
ℒ = −(1/N) Σ_t log softmax(z_t)[y_t], with y_t = token_{t+1}.
At initialisation z ≈ 0, so ℒ ≈ ln V (5.56 for V=260) — used as a sanity test.

## 2. RMSNorm

RMSNorm(x) = g ⊙ x / √(mean(x²) + ε).
No centering, no bias. The statistic is computed in fp32 to avoid overflow /
precision loss of x² in fp16/bf16.

## 3. Rotary positional embeddings

For each pair (i, i + D/2), i < D/2, with ω_i = θ^{−2i/D}, position m rotates the pair
by angle mω_i:

  [x_i', x_{i+D/2}'] = [x_i cos mω_i − x_{i+D/2} sin mω_i,  x_{i+D/2} cos mω_i + x_i sin mω_i].

Implemented as x·cos + rotate_half(x)·sin. Since rotations are orthogonal and
R_mᵀR_n = R_{n−m}, the attention score ⟨R_m q, R_n k⟩ = ⟨q, R_{n−m} k⟩ depends on
the relative offset only. RoPE is applied to Q and K, never to V.

## 4. Causal grouped-query attention

Q = XW_q ∈ ℝ^{T×H×D}, K = XW_k, V = XW_v ∈ ℝ^{T×H_kv×D}. Query head h uses KV head
⌊h / (H/H_kv)⌋. For each head:

  Attn(Q, K, V) = softmax(QKᵀ/√D + M) V,  M_{ij} = 0 if j ≤ i + offset else −∞,

where offset = T_kv − T_q (zero without cache). H_kv = H is MHA, H_kv = 1 is MQA.

KV cache memory per token per layer is
2·H_kv·D·bytes instead of 2·H·D·bytes, i.e. reduced by H/H_kv.

## 5. SwiGLU feed-forward

FFN(x) = W₂ (SiLU(W₁x) ⊙ W₃x), SiLU(u) = u·σ(u), W₁, W₃ ∈ ℝ^{f×d}, W₂ ∈ ℝ^{d×f}.
With f = 8d/3 the parameter count 3df equals that of a 4d GELU MLP (2·4d·d).

## 6. Residual block (pre-norm)

h = x + Attn(RMSNorm(x)),  y = h + FFN(RMSNorm(h)).
The residual path is an identity, so gradients reach early layers unattenuated.
Output projections W_o and W₂ are initialised with σ = 0.02/√(2L) so that the sum
of 2L residual contributions has O(1) variance.

## 7. KV cache

During decoding at step t only the new token is processed; its K, V are written at
position t of a pre-allocated buffer and attention uses K_{0..t}, V_{0..t}. Each
decode step then costs O(t·d) attention instead of O(t²·d) for recomputation.
Correctness criterion (tested): logits from prefill + incremental decoding equal
full-sequence logits to 1e-5.

## 8. Parameter count (no biases, tied embeddings)

N = V·d + L·[2d·HD + 2d·H_kv·D + 3d·f + 2d] + d.
Checked exactly against the implementation in `tests/test_model.py`.

## References

- Vaswani et al., 2017 — Attention Is All You Need.
- Zhang & Sennrich, 2019 — Root Mean Square Layer Normalization.
- Su et al., 2021 — RoFormer: Enhanced Transformer with Rotary Position Embedding.
- Shazeer, 2020 — GLU Variants Improve Transformer.
- Ainslie et al., 2023 — GQA: Training Generalized Multi-Query Transformer Models.
- Touvron et al., 2023 — Llama 2.
- Hoffmann et al., 2022 — Training Compute-Optimal Large Language Models.

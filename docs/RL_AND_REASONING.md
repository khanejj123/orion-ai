# Reinforcement learning (RLVR / GRPO) and the reasoning engine

## 1. Objectives (`orion/reinforcement/grpo.py`)

| Choice | Options | Reference |
|---|---|---|
| Advantage | `grpo` (mean/std), `drgrpo` (mean only), `rloo` (leave-one-out) | Shao et al. 2024; Liu et al. 2025; Ahmadian et al. 2024 |
| Objective | `grpo` (PPO-clipped ratio, asymmetric clip-higher) / `pg` (simplified REINFORCE + group baseline) | Schulman et al. 2017; Yu et al. 2025 (DAPO) |
| KL to reference | k3 estimator, coefficient β (`kl_coef`), 0 by default | Schulman 2020 |
| Token aggregation | `token_mean` (DAPO), `seq_mean_token_mean` (GRPO), `seq_mean_token_sum_norm` (Dr. GRPO) | |

`pg` and `grpo` have the same gradient exactly on-policy at the first update (tested). They
differ when several optimisation epochs reuse a batch: only the clipped objective keeps the
updates inside a trust region (the clipped tokens receive zero gradient — tested).

**Simplified vs full GRPO.** `objective="pg"` with one epoch is a simplified policy gradient.
Full GRPO = group sampling + group-normalised advantages + importance ratio against π_old +
clipping + (optionally) KL to a reference + multiple minibatch epochs. The local trainer
implements both and logs which one ran.

## 2. Local trainer (`orion/reinforcement/local_grpo.py`)

Group sampling with the KV cache, verifiable rewards, zero-variance groups dropped (counted
as `frac_zero_var_groups`), old/reference log-probs recomputed by forward passes at the
sampling temperature (no sampler/learner mismatch), minibatch PPO epochs, gradient
clipping. Explicit budgets: `max_steps`, `max_rollout_tokens`, `max_wall_time_s` — the run
stops at the first one reached and records `stop_reason`. Logged per step: reward mean/std,
train accuracy, length, truncation rate, clip fraction, KL to π_old and to the reference,
entropy proxy, grad norm, rollout tokens, hacking warnings.

## 3. Rewards (`orion/rewards`)

`math_reward`: exactly one final-answer marker (several → 0 and a `multiple_answers` flag),
SymPy equivalence, format bonus 0 by default, optional truncation penalty. `code_reward`:
sandboxed tests, flags solutions that ship their own asserts.

## 4. Reward-hacking monitor (`orion/reinforcement/hacking.py`)

Signals: length exploitation (reward–length correlation + fast length growth), proxy
divergence (train reward ↑ while held-out verified accuracy ↓), answer collapse across
prompts, multiple answer markers, degenerate repetition, truncation, low signal (most groups
with identical rewards). Warnings are prompts to read samples, not proofs.

## 5. Tinker (remote LoRA RL) — audit of notebook 03 against SDK 0.43.0 and the docs

Verified by installing `tinker==0.43.0` and reading its source, and the public loss docs
(`tinker-docs.thinkingmachines.ai/tinker/losses/`, `/losses/ppo/`):

| # | Finding in `ORION_03_Overnight_Tinker.ipynb` | Severity | Fix in this branch |
|---|---|---|---|
| T1 | RL datum layout (`target_tokens`, `logprobs`, `advantages`, prompt positions zero-filled, next-token shift) matches what the RL losses require; no `weights` key (which the server rejects). | OK | `rl_datum_fields` reproduces it, tested |
| T2 | `importance_sampling` + mean-centred rewards is a simplified, unclipped policy gradient — the notebook says so honestly. Not GRPO. | info | use `loss_fn="ppo"` with `ppo_loss_config(0.2, 0.28)` for clipped GRPO |
| T3 | Tinker losses **sum** over tokens, so each completion's weight grows with its length: a length bias in the update. | major | scale advantages with `advantage_scale(..., "seq_mean_token_sum_norm" or "token_mean")` |
| T4 | Rollouts sampled at temperature 0.8 while the learner scores tokens at temperature 1: unless the sampler's returned log-probs are of the *untempered* policy, the importance ratio is biased. Not confirmed in the docs I read. | major (to verify) | sample RL rollouts at temperature 1.0 (Tinker cookbook default) or verify the semantics first |
| T5 | Sampling is awaited one prompt at a time → latency-bound, no concurrency. | minor (cost/time) | submit all `sample()` futures, then await them |
| T6 | Held-out evaluation on 20 questions: the 95% CI half-width is about ±20 points; differences < ~40 points are not detectable. | major (scientific) | evaluate ≥ 200 GSM8K test items, report Wilson CI + McNemar (`orion.evaluation`) |
| T7 | Budget cap counts calls, not tokens; no hard stop on tokens. | minor | `BudgetGuard` reserves worst-case tokens before every call; `require_paid_opt_in()` |
| T8 | No KL term (allowed; Tinker has none built in). | info | optional KL penalty folded into per-token advantages (`rl_datum_fields(..., ref_logprobs, kl_coef)`) using `compute_logprobs` of the base model |
| T9 | `MODEL='Qwen/Qwen3.5-4B'` must exist in the service's model list. | check before running | `ServiceClient().get_server_capabilities()` lists supported models |

Nothing in this repository calls the Tinker service; no paid run was started.

## 6. Reasoning engine (`orion/reasoning`)

* `math_verify.is_equivalent`: LaTeX normalisation → SymPy; exact rationals (0.5 = 1/2,
  3.14 ≠ π), tuples element-wise, equations by RHS, units/percent/degree stripping, timeout.
* `code_sandbox`: subprocess with `python -I`, rlimits (CPU, memory, file size, files),
  wall-clock timeout with process-group kill, empty env, temp cwd. **Not** a security boundary:
  use a container with `--network none` for RL at scale.
* Strategies: greedy, self-consistency (with SymPy-canonical clustering), best-of-N (any
  scorer), candidate ranking (votes + log-prob + verifier), adaptive self-consistency (stop when
  P(leader is the majority) ≥ 0.95 under a Beta posterior), experimental beam search over steps.
* Every decision reports its cost (samples, tokens) so strategies are compared at equal compute.

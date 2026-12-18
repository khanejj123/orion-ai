# Evaluation lab

```python
from orion.evaluation import EvalRunner, compare_reports, ablation_table, error_analysis, tasks
from orion.evaluation.generators import HFGenerator   # or OrionGenerator / VLLMGenerator
gen = HFGenerator("Qwen/Qwen2.5-0.5B-Instruct")
EvalRunner(gen, batch_size=16).run(tasks.gsm8k(limit=500), out_dir="experiments/eval/qwen05-base")
EvalRunner(gen, batch_size=8).run(tasks.gsm8k(limit=500), n_samples=10, temperature=0.8,
                                  out_dir="experiments/eval/qwen05-base-k10")      # pass@k
compare_reports("experiments/eval/qwen05-base", "experiments/eval/qwen05-qlora")     # paired
```

| Task | Metric | Protocol |
|---|---|---|
| GSM8K | exact numeric match after the last `####` (strict) | lenient extraction reported separately, never mixed |
| MATH-500 | SymPy equivalence of the last `\boxed{}` | breakdown by level / subject in error analysis |
| ARC-Challenge | letter accuracy (`Answer: X`) | generative; log-likelihood scoring is a planned alternative |
| HumanEval / MBPP | pass@1, pass@k (unbiased estimator) | sandboxed execution, timeout per program |

Reported for every run: accuracy with Wilson 95% CI, pass@k, error categories (`no_answer`,
`wrong_answer`, `test_failed`, `runtime_error`, `timeout`), generated tokens/s, latency per item,
mean generated tokens, peak GPU memory, minimum detectable effect for the sample size, and the
number of items excluded as contaminated. Comparisons between two models use the *same items*
and paired statistics (bootstrap CI of the difference, exact McNemar).

Rules: test sets are never used for training, prompt tuning or checkpoint selection; use a
validation split for those. Sample size: with n = 50, differences smaller than ~28 accuracy
points are not reliably detectable (see `min_detectable_effect`).

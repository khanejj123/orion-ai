"""Evaluation lab: tasks (GSM8K, MATH-500, ARC-Challenge, HumanEval, MBPP), metrics with
uncertainty, runner, paired comparisons, ablation tables and error analysis."""

from orion.evaluation.metrics import (
    bootstrap_ci,
    mcnemar_exact,
    min_detectable_effect,
    paired_bootstrap_diff,
    pass_at_k,
    perplexity,
    wilson_interval,
)
from orion.evaluation.runner import (
    EvalReport,
    EvalRunner,
    Generation,
    ablation_table,
    compare_reports,
    error_analysis,
)

__all__ = [
    "EvalReport",
    "EvalRunner",
    "Generation",
    "ablation_table",
    "bootstrap_ci",
    "compare_reports",
    "error_analysis",
    "mcnemar_exact",
    "min_detectable_effect",
    "paired_bootstrap_diff",
    "pass_at_k",
    "perplexity",
    "wilson_interval",
]

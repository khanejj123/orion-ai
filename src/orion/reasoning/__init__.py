"""Reasoning engine: answer extraction, SymPy verification, sandboxed code execution,
self-consistency, best-of-N, adaptive compute, candidate ranking and (experimental) search."""

from orion.reasoning.answer_extraction import extract_boxed, extract_choice, extract_gsm8k, extract_marked
from orion.reasoning.code_sandbox import ExecutionResult, check_solution, run_python
from orion.reasoning.math_verify import canonical_form, is_equivalent, normalize_answer
from orion.reasoning.strategies import (
    Candidate,
    Decision,
    adaptive_self_consistency,
    best_of_n,
    greedy,
    majority_vote,
    prob_leader_is_majority,
    rank_candidates,
    self_consistency,
)
from orion.reasoning.tree_search import SearchResult, beam_search

__all__ = [
    "Candidate",
    "Decision",
    "ExecutionResult",
    "SearchResult",
    "adaptive_self_consistency",
    "beam_search",
    "best_of_n",
    "canonical_form",
    "check_solution",
    "extract_boxed",
    "extract_choice",
    "extract_gsm8k",
    "extract_marked",
    "greedy",
    "is_equivalent",
    "majority_vote",
    "normalize_answer",
    "prob_leader_is_majority",
    "rank_candidates",
    "run_python",
    "self_consistency",
]

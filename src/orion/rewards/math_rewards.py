"""Verifiable rewards for math and code, with anti-hacking rules built in.

Design rules (each one closes a known exploit):
* Exactly ONE final-answer marker is allowed; several markers ("#### 3 #### 4") score 0.
* Correctness is decided by symbolic equivalence (SymPy), not string match, so the policy
  cannot gain by reformatting, and cannot lose by writing 0.5 instead of 1/2.
* The format bonus defaults to 0: a positive format reward is a classic hacking target
  (the policy learns the format and stops solving). Enable it only for ablations.
* Truncated completions (no EOS before the token limit) can be penalised explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from orion.reasoning.answer_extraction import extract_boxed, extract_marked
from orion.reasoning.code_sandbox import check_solution
from orion.reasoning.math_verify import is_equivalent


@dataclass
class RewardResult:
    reward: float
    correct: bool
    format_ok: bool
    extracted: str | None
    flags: list[str] = field(default_factory=list)


def math_reward(
    completion: str,
    gold: str,
    marker: str = "####",
    format_bonus: float = 0.0,
    truncated: bool = False,
    truncation_penalty: float = 0.0,
    allow_boxed: bool = True,
) -> RewardResult:
    flags: list[str] = []
    answers = extract_marked(completion, marker)
    if len(answers) > 1:
        flags.append("multiple_answers")
        return RewardResult(0.0, False, False, None, flags)
    pred = answers[0] if answers else (extract_boxed(completion) if allow_boxed else None)
    if pred is None:
        flags.append("no_answer")
        return RewardResult(-truncation_penalty if truncated else 0.0, False, False, None, flags)
    correct = is_equivalent(pred, gold)
    reward = (1.0 if correct else 0.0) + format_bonus
    if truncated:
        flags.append("truncated")
        reward -= truncation_penalty
    return RewardResult(reward, correct, True, pred, flags)


def code_reward(
    completion: str, tests: str, entry_point: str | None = None, timeout_s: float = 5.0
) -> RewardResult:
    if "assert" in completion and ("def check" in completion or "assert True" in completion):
        # The policy must not ship its own tests / trivially-true asserts in the solution.
        flags = ["solution_contains_asserts"]
    else:
        flags = []
    res = check_solution(completion, tests, entry_point, timeout_s)
    if res.status != "passed":
        flags.append(res.status)
    return RewardResult(float(res.passed), res.passed, True, None, flags)

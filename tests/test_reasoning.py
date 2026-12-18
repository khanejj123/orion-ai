import os
import random

import pytest

from orion.reasoning import (
    Candidate,
    adaptive_self_consistency,
    beam_search,
    best_of_n,
    canonical_form,
    check_solution,
    extract_boxed,
    extract_choice,
    extract_gsm8k,
    greedy,
    is_equivalent,
    majority_vote,
    prob_leader_is_majority,
    rank_candidates,
    run_python,
    self_consistency,
)


# ------------------------------------------------------------- extraction
def test_extract_boxed_nested() -> None:
    assert (
        extract_boxed(r"so \boxed{\frac{1}{2}} and finally \boxed{\frac{\sqrt{3}}{2}}")
        == r"\frac{\sqrt{3}}{2}"
    )
    assert extract_boxed("no box") is None


def test_extract_gsm8k_strict_vs_lenient() -> None:
    assert extract_gsm8k("3+4=7\n#### 1,234.0") == "1234"
    assert extract_gsm8k("The answer is 42.") is None
    assert extract_gsm8k("The answer is 42.", strict=False) == "42"
    assert extract_gsm8k("#### $18") == "18"


def test_extract_choice() -> None:
    assert extract_choice("I think the answer is (B). Final answer: C") == "C"
    assert extract_choice(r"\boxed{D}") == "D"


# ------------------------------------------------------------- SymPy verification
@pytest.mark.parametrize(
    "pred,gold",
    [
        ("0.5", r"\frac{1}{2}"),
        (r"\dfrac{\sqrt{3}}{2}", "sqrt(3)/2"),
        ("x = 3", "3"),
        ("(1, 2)", r"\left(1,2\right)"),
        (r"10\%", "10"),
        ("1,000", "1000"),
        (r"30^\circ", "30"),
        (r"2\sqrt{2}", r"\sqrt{8}"),
        (r"\frac{2}{4}", r"\frac{1}{2}"),
        (r"\pi/2", r"\frac{\pi}{2}"),
        ("2x+2", "2(x+1)"),
        (r"\text{(A)}", "(A)"),
    ],
)
def test_equivalent(pred: str, gold: str) -> None:
    assert is_equivalent(pred, gold)


@pytest.mark.parametrize(
    "pred,gold",
    [("3.14", r"\pi"), ("1/3", "0.33"), ("(1, 2)", "(2, 1)"), ("x+1", "x-1"), (None, "1"), ("", "1")],
)
def test_not_equivalent(pred: str | None, gold: str) -> None:
    assert not is_equivalent(pred, gold)


def test_canonical_form_clusters() -> None:
    assert canonical_form("1/2") == canonical_form("0.5") == canonical_form(r"\frac{2}{4}")


# ------------------------------------------------------------- sandbox
def test_sandbox_pass_fail_timeout_memory() -> None:
    sol = "def add(a, b):\n    return a + b\n"
    assert check_solution(sol, "def check(f):\n    assert f(2, 3) == 5\n", "add").passed
    assert check_solution(sol, "def check(f):\n    assert f(2, 3) == 6\n", "add").status == "failed"
    assert run_python("while True: pass", timeout_s=1.0).status == "timeout"
    if os.name == "posix":  # rlimits (memory cap) exist on POSIX only
        assert run_python("x = bytearray(4 * 1024**3)", memory_mb=256).status == "error"
    # HOME points to the per-run temporary directory, on every platform
    assert "orion_sandbox_" in run_python("import os; print(os.environ.get('HOME'))").stdout


# ------------------------------------------------------------- strategies
class FakeSampler:
    """Returns the correct answer with prob p, otherwise a random wrong answer."""

    def __init__(self, p: float, seed: int = 0) -> None:
        self.p, self.rng = p, random.Random(seed)

    def __call__(self, prompt: str, n: int, temperature: float) -> list[Candidate]:
        if temperature == 0.0:
            return [Candidate("#### 7", 3, -1.0)]
        out = []
        for _ in range(n):
            ok = self.rng.random() < self.p
            ans = 7 if ok else self.rng.choice([1, 2, 3, 4, 5])
            out.append(Candidate(f"#### {ans}", 3, -0.5 if ok else -2.0))
        return out


def test_majority_vote_with_canonicalisation() -> None:
    ans, shares = majority_vote(["1/2", "0.5", "3", None], canonical_form)
    assert ans == "1/2" and abs(shares["1/2"] - 2 / 3) < 1e-9


def test_self_consistency_beats_single_sample_when_errors_spread() -> None:
    s = FakeSampler(0.4, seed=1)
    single = sum(extract_gsm8k(s("q", 1, 0.7)[0].text) == "7" for _ in range(300)) / 300
    sc = sum(self_consistency(s, "q", extract_gsm8k, n=9).answer == "7" for _ in range(300)) / 300
    assert sc > single + 0.2


def test_greedy_best_of_n_and_ranking() -> None:
    s = FakeSampler(0.3, seed=2)
    assert greedy(s, "q", extract_gsm8k).answer == "7"
    d = best_of_n(s, "q", extract_gsm8k, score=lambda c: c.mean_logprob, n=8)
    assert d.n_samples == 8
    ranked = rank_candidates(s("q", 10, 0.7), extract_gsm8k)
    assert ranked[0][1] >= ranked[-1][1]


def test_adaptive_sc_saves_samples_on_easy_questions() -> None:
    easy, hard = FakeSampler(0.95, 3), FakeSampler(0.45, 4)
    n_easy = sum(
        adaptive_self_consistency(easy, "q", extract_gsm8k, max_samples=16).n_samples for _ in range(50)
    )
    n_hard = sum(
        adaptive_self_consistency(hard, "q", extract_gsm8k, max_samples=16).n_samples for _ in range(50)
    )
    assert n_easy / 50 < 6 and n_hard > n_easy


def test_prob_leader_is_majority() -> None:
    assert prob_leader_is_majority(0, 0) == 0.5
    assert prob_leader_is_majority(5, 0) > 0.98
    assert abs(prob_leader_is_majority(3, 3) - 0.5) < 1e-12


def test_beam_search_solves_toy_puzzle() -> None:
    """Reach 10 from 0 with steps +1/+2/+3 in <= 4 steps; value = closeness to target."""

    def total(s: list[str]) -> int:
        return sum(int(x) for x in s)

    res = beam_search(
        [],
        expand=lambda s, k: ["1", "2", "3"],
        value=lambda s: 1.0 - abs(10 - total(s)) / 10,
        is_terminal=lambda s: total(s) >= 10 or len(s) >= 4,
        beam_width=3,
        max_depth=4,
    )
    assert res.best is not None and total(res.best) == 10 and res.best_value == 1.0

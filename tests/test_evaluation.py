import math
import random
from itertools import combinations
from pathlib import Path

import pytest
import torch

from orion.evaluation import (
    EvalRunner,
    Generation,
    ablation_table,
    bootstrap_ci,
    compare_reports,
    error_analysis,
    mcnemar_exact,
    min_detectable_effect,
    paired_bootstrap_diff,
    pass_at_k,
    wilson_interval,
)
from orion.evaluation import tasks as T
from orion.evaluation.generators import OrionGenerator
from orion.model import OrionConfig, OrionTransformer
from orion.tokenizer import ByteTokenizer


def test_pass_at_k_matches_combinatorial_definition() -> None:
    n, c = 10, 3
    for k in (1, 2, 5):
        exact = 1 - sum(1 for s in combinations(range(n), k) if all(i >= c for i in s)) / math.comb(n, k)
        assert abs(pass_at_k(n, c, k) - exact) < 1e-12
    assert pass_at_k(5, 0, 1) == 0.0 and pass_at_k(5, 5, 3) == 1.0


def test_wilson_and_bootstrap() -> None:
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2
    lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
    assert lo < 0.5 < hi
    assert 0.27 < min_detectable_effect(50) < 0.29


def test_paired_tests() -> None:
    rng = random.Random(0)
    a = [rng.random() < 0.5 for _ in range(400)]
    b = [x or rng.random() < 0.3 for x in a]  # b strictly improves
    res = paired_bootstrap_diff([float(x) for x in a], [float(x) for x in b])
    assert res["diff"] > 0 and res["ci_low"] > 0 and res["p_value_b_not_better"] < 0.01
    m = mcnemar_exact(a, b)
    assert m["b_breaks_a"] == 0 and m["p_value"] < 1e-6
    assert mcnemar_exact(a, a)["p_value"] == 1.0


class EchoGenerator:
    """Returns pre-scripted completions (by prompt) for deterministic runner tests."""

    def __init__(self, name: str, answers: dict[str, list[str]]) -> None:
        self.name, self.answers = name, answers

    def generate(self, prompts, max_new_tokens, temperature, n, stop):  # type: ignore[no-untyped-def]
        return [[Generation(t, len(t.split())) for t in self.answers[p][:n]] for p in prompts]


def _gsm_task() -> T.Task:
    recs = [{"question": f"q{i}", "answer": f"... #### {i}"} for i in range(6)]
    return T.gsm8k(recs)


def test_runner_end_to_end_and_comparison(tmp_path: Path) -> None:
    task = _gsm_task()
    base = {it.prompt: [f"#### {i if i < 3 else 99}", f"#### {i}"] for i, it in enumerate(task.items)}
    tuned = {it.prompt: [f"#### {i if i < 5 else 99}", f"#### {i}"] for i, it in enumerate(task.items)}
    tuned[task.items[0].prompt][0] = "I am not sure"
    r1 = EvalRunner(EchoGenerator("base", base)).run(
        task, n_samples=2, temperature=0.7, out_dir=tmp_path / "b", ks=(1, 2)
    )
    r2 = EvalRunner(EchoGenerator("sft", tuned)).run(
        task, n_samples=2, temperature=0.7, out_dir=tmp_path / "s", ks=(1, 2)
    )
    assert r1.accuracy == 0.5 and r1.pass_at_k["pass@2"] == 1.0
    assert r2.categories == {"no_answer": 1, "correct": 4, "wrong_answer": 1}
    cmp = compare_reports(tmp_path / "b", tmp_path / "s")
    assert cmp["mcnemar"]["b_fixes_a"] == 2 and cmp["mcnemar"]["b_breaks_a"] == 1
    assert "| base |" in ablation_table({"base": tmp_path / "b", "sft": tmp_path / "s"})
    assert error_analysis(tmp_path / "s")["categories"]["no_answer"]["count"] == 1


def test_contaminated_items_excluded(tmp_path: Path) -> None:
    task = _gsm_task()
    gen = EchoGenerator("m", {it.prompt: ["#### 0"] for it in task.items})
    rep = EvalRunner(gen).run(task, exclude_ids={"gsm8k/0", "gsm8k/1"})
    assert rep.n_items == 4 and rep.excluded_contaminated == 2


def test_math_arc_code_scoring() -> None:
    m = T.math500([{"problem": "p", "answer": r"\frac{1}{2}", "unique_id": "x", "level": 2}])
    assert m.score(r"... \boxed{0.5}", m.items[0]).correct
    arc = T.arc_challenge(
        [
            {
                "id": "a",
                "question": "Q?",
                "choices": {"label": ["A", "B"], "text": ["x", "y"]},
                "answerKey": "B",
            }
        ]
    )
    assert arc.score("Answer: B", arc.items[0]).correct and not arc.score("Answer: A", arc.items[0]).correct
    he = T.humaneval(
        [
            {
                "task_id": "h/0",
                "prompt": "def inc(x):\n",
                "entry_point": "inc",
                "test": "def check(f):\n    assert f(1) == 2\n",
            }
        ]
    )
    assert he.score("    return x + 1\n", he.items[0]).correct
    assert he.score("    return x\n", he.items[0]).category == "test_failed"
    mb = T.mbpp(
        [{"task_id": 1, "text": "Add one.", "test_list": ["assert inc(1) == 2"], "test_setup_code": ""}]
    )
    assert mb.score("```python\ndef inc(x):\n    return x + 1\n```", mb.items[0]).correct


def test_orion_generator_runs() -> None:
    tok = ByteTokenizer()
    model = OrionTransformer(
        OrionConfig(vocab_size=260, max_seq_len=128, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1)
    ).eval()
    gen = OrionGenerator(model, tok, eos_id=tok.EOS)
    task = T.gsm8k([{"question": "1+1", "answer": "#### 2"}])
    task.max_new_tokens = 8
    rep = EvalRunner(gen).run(task)
    assert rep.n_items == 1 and rep.tokens_per_s > 0
    assert torch.isfinite(torch.tensor(rep.latency_s_per_item))


@pytest.mark.parametrize("k", [1, 3])
def test_pass_at_k_monotone(k: int) -> None:
    assert pass_at_k(10, 2, k) <= pass_at_k(10, 2, k + 1)

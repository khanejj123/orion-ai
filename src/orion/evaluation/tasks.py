"""Benchmark task definitions: prompt formatting, loading and scoring.

Loaders stream from the Hugging Face Hub (``datasets``) only when called; every task can also
be built from local records (tests, offline evaluation). Scoring is deterministic and
returns an error category for error analysis.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from orion.reasoning.answer_extraction import extract_boxed, extract_choice, extract_gsm8k
from orion.reasoning.code_sandbox import check_solution
from orion.reasoning.math_verify import is_equivalent


@dataclass
class Item:
    id: str
    prompt: str
    reference: Any
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    correct: bool
    extracted: str | None
    category: str  # correct | no_answer | wrong_answer | test_failed | runtime_error | timeout


@dataclass
class Task:
    name: str
    items: list[Item]
    score: Callable[[str, Item], Score]
    stop: list[str] = field(default_factory=list)
    max_new_tokens: int = 512


GSM8K_INSTRUCTION = (
    "Solve the problem step by step, then give the final number on a last line starting with ####.\n\n"
)
MATH_INSTRUCTION = "Solve the problem. Put the final answer in \\boxed{}.\n\n"


def _score_gsm8k(completion: str, item: Item) -> Score:
    pred = extract_gsm8k(completion, strict=True)
    if pred is None:
        return Score(False, None, "no_answer")
    ok = is_equivalent(pred, str(item.reference))
    return Score(ok, pred, "correct" if ok else "wrong_answer")


def _score_math(completion: str, item: Item) -> Score:
    pred = extract_boxed(completion)
    if pred is None:
        return Score(False, None, "no_answer")
    ok = is_equivalent(pred, str(item.reference))
    return Score(ok, pred, "correct" if ok else "wrong_answer")


def _score_choice(completion: str, item: Item) -> Score:
    pred = extract_choice(completion, "".join(item.meta.get("labels", "ABCDE")))
    if pred is None:
        return Score(False, None, "no_answer")
    ok = pred == item.reference
    return Score(ok, pred, "correct" if ok else "wrong_answer")


def _score_code(completion: str, item: Item) -> Score:
    code = _extract_code(completion)
    program = item.meta.get("prefix", "") + code
    res = check_solution(
        program, item.reference, item.meta.get("entry_point"), item.meta.get("timeout_s", 5.0)
    )
    cat = {"passed": "correct", "failed": "test_failed", "timeout": "timeout"}.get(
        res.status, "runtime_error"
    )
    return Score(res.passed, None, cat)


def _extract_code(text: str) -> str:
    if "```" in text:
        blocks = text.split("```")
        if len(blocks) >= 3:
            body = blocks[1]
            return body.split("\n", 1)[1] if body.lstrip().startswith(("python", "py")) else body
    return text


# ------------------------------------------------------------------ builders
def gsm8k(records: list[dict[str, Any]] | None = None, limit: int | None = None) -> Task:
    if records is None:
        from datasets import load_dataset  # type: ignore[attr-defined]

        records = list(load_dataset("openai/gsm8k", "main", split="test"))
    items = []
    for i, r in enumerate(records[:limit]):
        gold = extract_gsm8k(r["answer"]) if "####" in r["answer"] else r["answer"]
        items.append(Item(f"gsm8k/{i}", GSM8K_INSTRUCTION + r["question"], gold))
    return Task("gsm8k", items, _score_gsm8k, max_new_tokens=512)


def math500(records: list[dict[str, Any]] | None = None, limit: int | None = None) -> Task:
    if records is None:
        from datasets import load_dataset  # type: ignore[attr-defined]

        records = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    items = [
        Item(
            r.get("unique_id", f"math500/{i}"),
            MATH_INSTRUCTION + r["problem"],
            r["answer"],
            {"level": r.get("level"), "subject": r.get("subject")},
        )
        for i, r in enumerate(records[:limit])
    ]
    return Task("math500", items, _score_math, max_new_tokens=1024)


def arc_challenge(records: list[dict[str, Any]] | None = None, limit: int | None = None) -> Task:
    if records is None:
        from datasets import load_dataset  # type: ignore[attr-defined]

        records = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    items = []
    for r in records[:limit]:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        opts = "\n".join(f"({lab}) {t}" for lab, t in zip(labels, texts, strict=True))
        prompt = f"{r['question']}\n{opts}\nAnswer with the letter of the correct option, as 'Answer: X'."
        items.append(Item(r["id"], prompt, r["answerKey"], {"labels": "".join(labels)}))
    return Task("arc_challenge", items, _score_choice, max_new_tokens=256)


def humaneval(records: list[dict[str, Any]] | None = None, limit: int | None = None) -> Task:
    if records is None:
        from datasets import load_dataset  # type: ignore[attr-defined]

        records = list(load_dataset("openai/openai_humaneval", split="test"))
    items = [
        Item(r["task_id"], r["prompt"], r["test"], {"entry_point": r["entry_point"], "prefix": r["prompt"]})
        for r in records[:limit]
    ]
    return Task(
        "humaneval",
        items,
        _score_code,
        stop=["\ndef ", "\nclass ", "\nif __name__", "\nprint("],
        max_new_tokens=512,
    )


def mbpp(records: list[dict[str, Any]] | None = None, limit: int | None = None) -> Task:
    if records is None:
        from datasets import load_dataset  # type: ignore[attr-defined]

        records = list(load_dataset("google-research-datasets/mbpp", "full", split="test"))
    items = []
    for r in records[:limit]:
        tests = "\n".join(r["test_list"])
        prompt = (
            f"{r['text']}\nYour code should pass these tests:\n{tests}\n"
            "Write the Python function in a ```python block."
        )
        items.append(Item(f"mbpp/{r['task_id']}", prompt, (r.get("test_setup_code") or "") + "\n" + tests))
    return Task("mbpp", items, _score_code, max_new_tokens=512)


TASKS: dict[str, Callable[..., Task]] = {
    "gsm8k": gsm8k,
    "math500": math500,
    "arc_challenge": arc_challenge,
    "humaneval": humaneval,
    "mbpp": mbpp,
}

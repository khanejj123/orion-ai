"""Evaluation runner: generation, scoring, uncertainty, efficiency and error analysis.

    runner = EvalRunner(generator)          # any object implementing ``Generator``
    report = runner.run(tasks.gsm8k(limit=200), n_samples=1, out_dir="experiments/eval/base")
    compare_reports("experiments/eval/base", "experiments/eval/sft")   # paired statistics

Outputs per run: ``predictions.jsonl`` (one line per item with all samples, extracted
answers and categories) and ``summary.json``. Never edit these by hand.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from orion.evaluation.metrics import (
    mcnemar_exact,
    mean_pass_at_k,
    min_detectable_effect,
    paired_bootstrap_diff,
    wilson_interval,
)
from orion.evaluation.tasks import Task


@dataclass
class Generation:
    text: str
    n_tokens: int


class Generator(Protocol):
    name: str

    def generate(
        self, prompts: list[str], max_new_tokens: int, temperature: float, n: int, stop: list[str]
    ) -> list[list[Generation]]: ...


@dataclass
class EvalReport:
    task: str
    model: str
    n_items: int
    n_samples: int
    temperature: float
    accuracy: float  # sample 0 (greedy when temperature == 0)
    accuracy_ci95: tuple[float, float]
    pass_at_k: dict[str, float] = field(default_factory=dict)
    categories: dict[str, int] = field(default_factory=dict)
    tokens_per_s: float = 0.0
    latency_s_per_item: float = 0.0
    mean_gen_tokens: float = 0.0
    peak_gpu_mem_gb: float | None = None
    min_detectable_effect: float = 0.0
    excluded_contaminated: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class EvalRunner:
    def __init__(self, generator: Generator, batch_size: int = 8) -> None:
        self.gen = generator
        self.batch_size = batch_size

    def run(
        self,
        task: Task,
        n_samples: int = 1,
        temperature: float = 0.0,
        out_dir: str | Path | None = None,
        exclude_ids: set[str] | None = None,
        ks: tuple[int, ...] = (1, 5, 10),
        meta: dict[str, Any] | None = None,
    ) -> EvalReport:
        items = [it for it in task.items if not exclude_ids or it.id not in exclude_ids]
        excluded = len(task.items) - len(items)
        rows: list[dict[str, Any]] = []
        gen_tokens = 0
        t_gen = 0.0
        peak = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:  # pragma: no cover
            torch = None  # type: ignore[assignment]
        for s in range(0, len(items), self.batch_size):
            batch = items[s : s + self.batch_size]
            t0 = time.perf_counter()
            outs = self.gen.generate(
                [it.prompt for it in batch], task.max_new_tokens, temperature, n_samples, task.stop
            )
            t_gen += time.perf_counter() - t0
            for it, samples in zip(batch, outs, strict=True):
                scores = [task.score(g.text, it) for g in samples]
                gen_tokens += sum(g.n_tokens for g in samples)
                rows.append(
                    {
                        "id": it.id,
                        "reference": str(it.reference),
                        "samples": [
                            {"text": g.text, "n_tokens": g.n_tokens, **asdict(sc)}
                            for g, sc in zip(samples, scores, strict=True)
                        ],
                        "meta": it.meta if not callable(it.meta) else {},
                    }
                )
        if torch is not None and torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2**30
        first = [r["samples"][0]["correct"] for r in rows]
        n_ok = sum(first)
        report = EvalReport(
            task=task.name,
            model=self.gen.name,
            n_items=len(rows),
            n_samples=n_samples,
            temperature=temperature,
            accuracy=n_ok / max(1, len(rows)),
            accuracy_ci95=wilson_interval(n_ok, len(rows)),
            pass_at_k={
                f"pass@{k}": mean_pass_at_k([[s["correct"] for s in r["samples"]] for r in rows], k)
                for k in ks
                if k <= n_samples
            },
            categories=dict(Counter(r["samples"][0]["category"] for r in rows)),
            tokens_per_s=gen_tokens / t_gen if t_gen else 0.0,
            latency_s_per_item=t_gen / max(1, len(rows)),
            mean_gen_tokens=gen_tokens / max(1, len(rows) * n_samples),
            peak_gpu_mem_gb=peak,
            min_detectable_effect=min_detectable_effect(
                max(1, len(rows)), max(0.05, min(0.95, n_ok / max(1, len(rows))))
            ),
            excluded_contaminated=excluded,
            meta=meta or {},
        )
        if out_dir is not None:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, default=str) + "\n")
            (out / "summary.json").write_text(json.dumps(asdict(report), indent=2, default=str))
        return report


def _load(dir_: str | Path) -> tuple[dict[str, Any], dict[str, bool]]:
    d = Path(dir_)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    correct = {}
    for line in (d / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        correct[r["id"]] = bool(r["samples"][0]["correct"])
    return summary, correct


def compare_reports(baseline_dir: str | Path, candidate_dir: str | Path) -> dict[str, Any]:
    """Paired comparison on the intersection of item ids (same items, same order)."""
    sa, ca = _load(baseline_dir)
    sb, cb = _load(candidate_dir)
    if sa["task"] != sb["task"]:
        raise ValueError("different tasks")
    ids = sorted(set(ca) & set(cb))
    a = [ca[i] for i in ids]
    b = [cb[i] for i in ids]
    return {
        "task": sa["task"],
        "baseline": sa["model"],
        "candidate": sb["model"],
        "n_paired": len(ids),
        "baseline_acc": sum(a) / len(ids),
        "candidate_acc": sum(b) / len(ids),
        "paired_bootstrap": paired_bootstrap_diff([float(x) for x in a], [float(x) for x in b]),
        "mcnemar": mcnemar_exact(a, b),
    }


def ablation_table(report_dirs: dict[str, str | Path], metric: str = "accuracy") -> str:
    """Markdown table of several runs (rows) with accuracy, 95% CI and efficiency."""
    lines = [
        "| run | task | n | accuracy | 95% CI | tokens/s | gen tokens/item |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, d in report_dirs.items():
        s = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
        lo, hi = s["accuracy_ci95"]
        lines.append(
            f"| {name} | {s['task']} | {s['n_items']} | {s[metric]:.3f} | [{lo:.3f}, {hi:.3f}] | "
            f"{s['tokens_per_s']:.0f} | {s['mean_gen_tokens']:.0f} |"
        )
    return "\n".join(lines)


def error_analysis(run_dir: str | Path, n_examples: int = 5) -> dict[str, Any]:
    """Error categories with example ids, plus breakdown by metadata (e.g. MATH level)."""
    rows = [
        json.loads(line)
        for line in (Path(run_dir) / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_cat: dict[str, list[str]] = {}
    by_meta: dict[str, Counter[str]] = {}
    for r in rows:
        s0 = r["samples"][0]
        by_cat.setdefault(s0["category"], []).append(r["id"])
        for k, v in (r.get("meta") or {}).items():
            if isinstance(v, str | int) and k in ("level", "subject"):
                by_meta.setdefault(f"{k}={v}", Counter())[s0["category"]] += 1
    return {
        "categories": {k: {"count": len(v), "examples": v[:n_examples]} for k, v in by_cat.items()},
        "by_metadata": {k: dict(v) for k, v in by_meta.items()},
    }

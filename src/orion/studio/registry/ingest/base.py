"""Ingestor plug-in interface.

An ingestor turns files on disk into registry records. It must never invent values: when a file is
absent the corresponding record is ``pending`` (or the value is simply missing). New result formats
are supported by writing a function and decorating it with ``@register("<type>")``; the source
entry ``{type: <type>, ...}`` in ``studio.yaml`` then routes to it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orion.studio.schemas import (
    CostRecord,
    DatasetRecord,
    EvalRecord,
    IngestIssue,
    Metric,
    ModelRecord,
    RunRecord,
    Series,
    SourceRef,
)


@dataclass
class IngestContext:
    root: Path  # project root used to resolve relative paths

    def resolve(self, p: str | Path) -> Path:
        p = Path(p).expanduser()
        return p if p.is_absolute() else (self.root / p)


@dataclass
class IngestResult:
    models: list[ModelRecord] = field(default_factory=list)
    runs: list[RunRecord] = field(default_factory=list)
    evals: list[EvalRecord] = field(default_factory=list)
    costs: list[CostRecord] = field(default_factory=list)
    datasets: list[DatasetRecord] = field(default_factory=list)
    issues: list[IngestIssue] = field(default_factory=list)

    def extend(self, other: IngestResult) -> None:
        self.models += other.models
        self.runs += other.runs
        self.evals += other.evals
        self.costs += other.costs
        self.datasets += other.datasets
        self.issues += other.issues


Ingestor = Callable[[dict[str, Any], IngestContext], IngestResult]
INGESTORS: dict[str, Ingestor] = {}


def register(name: str) -> Callable[[Ingestor], Ingestor]:
    def deco(fn: Ingestor) -> Ingestor:
        if name in INGESTORS:
            raise ValueError(f"ingestor {name!r} registered twice")
        INGESTORS[name] = fn
        return fn

    return deco


# ---------------------------------------------------------------- helpers shared by ingestors
def read_json(path: Path, issues: list[IngestIssue]) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # corrupt / partially written file: report, never guess
        issues.append(IngestIssue(str(path), "error", f"unreadable JSON ({type(e).__name__}: {e})"))
        return None


def read_jsonl(path: Path, issues: list[IngestIssue]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            bad += 1
    if bad:
        issues.append(
            IngestIssue(str(path), "warning", f"{bad} unparseable line(s) skipped (truncated write?)")
        )
    return rows


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def series_from_rows(
    rows: list[dict[str, Any]], x_key: str = "step", prefix: str = "", skip: tuple[str, ...] = ()
) -> list[Series]:
    """Every numeric field of step-indexed rows becomes a series. Rows without ``x_key`` are ignored."""
    acc: dict[str, tuple[list[float], list[float]]] = {}
    for r in rows:
        x = r.get(x_key)
        if x is None or not is_number(x):
            continue
        for k, v in r.items():
            if k == x_key or k in skip or not is_number(v):
                continue
            xs, ys = acc.setdefault(prefix + k, ([], []))
            xs.append(float(x))
            ys.append(float(v))
    return [Series(name=k, steps=xs, values=ys) for k, (xs, ys) in sorted(acc.items())]


def file_metric(
    name: str, value: Any, src: SourceRef, unit: str | None = None, split: str | None = None, **detail: Any
) -> Metric:
    return Metric(
        name=name, value=value, provenance="file", source=src, unit=unit, split=split, detail=detail
    )


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

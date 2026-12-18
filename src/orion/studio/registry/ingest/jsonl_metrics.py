"""Generic ingestor for step-indexed JSONL logs, e.g. the V2 trainer's ``out_dir/metrics.jsonl`` and
``summary.json`` (``orion.training.trainer``). One source entry = one run; optionally one model."""

from __future__ import annotations

from typing import Any

from orion.studio.registry.ingest.base import (
    IngestContext,
    IngestResult,
    file_metric,
    is_number,
    read_json,
    read_jsonl,
    register,
    series_from_rows,
)
from orion.studio.schemas import IngestIssue, RunRecord, SourceRef


@register("jsonl_metrics")
def ingest_jsonl_metrics(spec: dict[str, Any], ctx: IngestContext) -> IngestResult:
    res = IngestResult()
    folder = ctx.resolve(spec["path"])
    run = RunRecord(
        id=spec["id"],
        model_id=spec.get("model_id"),
        kind=spec.get("kind", "pretrain"),
        status="pending",
        title=spec.get("title", spec["id"]),
    )
    res.runs.append(run)
    mfile = folder / spec.get("metrics_file", "metrics.jsonl")
    if not mfile.exists():
        res.issues.append(IngestIssue(str(mfile), "info", "metrics log absent: run pending"))
        return res
    rows = read_jsonl(mfile, res.issues)
    run.series = series_from_rows(rows, x_key=spec.get("x_key", "step"))
    run.sources.append(SourceRef.of(mfile))
    run.status = "in_progress"
    sfile = folder / spec.get("summary_file", "summary.json")
    if sfile.exists() and isinstance(summary := read_json(sfile, res.issues), dict):
        src = SourceRef.of(sfile)
        run.summary = [
            file_metric(k, v, src) for k, v in summary.items() if is_number(v) or isinstance(v, str)
        ]
        run.sources.append(src)
        run.status = "completed"
    return res

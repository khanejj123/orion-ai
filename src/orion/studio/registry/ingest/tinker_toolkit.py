"""Ingestor for the shared ``ORION_TINKER`` folder written by notebooks 03-08 (toolkit v2.1).

Layout read (written by ``Registry``, ``CostLedger``, ``RunState`` and ``evaluate`` in the toolkit)::

    ORION_TINKER/
      registry/<notebook>.json      {"checkpoints": {key: {path, saved, by}}, "results", "artifacts"}
      ledger/<stage>.json           {"committed_usd", "tokens": {model: {...}}, "calls", ...}
      <notebook>/run_state.json     {"stages": {name: {...done, sampler, ...}}, "history": {tag: [rows]}}
      <notebook>/eval/<tag>.jsonl   one row per (item, sample): id, domain, correct, tokens, truncated, ...

Which model each file belongs to is declared in the catalog (``configs/studio/tinker_catalog.yaml``),
so adding a model or a notebook is a config change, not a code change.
"""

from __future__ import annotations

import datetime as dt
import fnmatch
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from orion.studio.registry.ingest.base import (
    IngestContext,
    IngestResult,
    is_number,
    read_json,
    read_jsonl,
    register,
    series_from_rows,
    wilson,
)
from orion.studio.schemas import (
    Artifact,
    CostRecord,
    EvalRecord,
    IngestIssue,
    Metric,
    ModelRecord,
    RunRecord,
    SourceRef,
)

TIME_FMT = (
    "%Y-%m-%d %H:%M:%S"  # toolkit's time.strftime format (local time of the Colab runtime, usually UTC)
)


def _parse_time(s: Any) -> dt.datetime | None:
    if not isinstance(s, str):
        return None
    for fmt in (TIME_FMT, "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            pass
    return None


def _merged_registry(root: Path, res: IngestResult) -> tuple[dict[str, Any], dict[str, SourceRef]]:
    merged: dict[str, Any] = {"checkpoints": {}, "results": {}, "artifacts": {}}
    origin: dict[str, SourceRef] = {}
    for f in sorted((root / "registry").glob("*.json")):  # same merge order as Registry.d
        part = read_json(f, res.issues)
        if not isinstance(part, dict):
            continue
        src = SourceRef.of(f)
        for sec in merged:
            for k, v in (part.get(sec) or {}).items():
                merged[sec][k] = v
                origin[f"{sec}:{k}"] = src
    return merged, origin


def _eval_record(path: Path, nb: str, res: IngestResult) -> EvalRecord | None:
    rows = read_jsonl(path, res.issues)
    if not rows:
        return None
    n = len(rows)
    k = int(sum(int(r.get("correct", 0)) for r in rows))
    by_bench: dict[str, list[int]] = {}
    for r in rows:
        by_bench.setdefault(str(r.get("source", "?")), []).append(int(r.get("correct", 0)))
    extra: dict[str, Any] = {
        "notebook": nb,
        "samples_per_item": max((int(r.get("sample", 0)) for r in rows), default=0) + 1,
        "unique_items": len({r.get("id") for r in rows}),
        "truncation_rate": sum(int(bool(r.get("truncated"))) for r in rows) / n,
        "no_answer_rate": sum(int(bool(r.get("no_answer"))) for r in rows) / n,
        "mean_tokens": sum(float(r.get("tokens", 0)) for r in rows) / n,
        "domains": dict(Counter(str(r.get("domain", "?")) for r in rows)),
        "by_source": {
            s: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v), "ci95": wilson(sum(v), len(v))}
            for s, v in by_bench.items()
        },
        "stop_reasons": dict(Counter(str(r.get("stop_reason")) for r in rows)),
    }
    return EvalRecord(
        id=f"{nb}/{path.stem}",
        model_id=None,
        benchmark=path.stem,
        n=n,
        correct=k,
        accuracy=k / n,
        ci95=wilson(k, n),
        extra=extra,
        source=SourceRef.of(path),
    )


def _kind_of(tag: str) -> str:
    for k in ("pilot", "sft", "grpo", "opd", "kd", "distill", "ablation"):
        if k in tag:
            return k
    return "other"


@register("tinker_toolkit")
def ingest_tinker_toolkit(spec: dict[str, Any], ctx: IngestContext) -> IngestResult:
    res = IngestResult()
    root = ctx.resolve(spec["path"])
    catalog = yaml.safe_load(ctx.resolve(spec["catalog"]).read_text(encoding="utf-8"))
    now = dt.datetime.now(dt.timezone.utc)
    present = root.is_dir()
    if not present:
        res.issues.append(
            IngestIssue(str(root), "info", "ORION_TINKER folder absent: every Tinker model is pending")
        )

    reg, origin = _merged_registry(root, res) if present else ({"checkpoints": {}, "results": {}}, {})

    # ---- runs (run_state.json histories) and eval files, per notebook folder
    runs: dict[str, RunRecord] = {}
    evals: list[EvalRecord] = []
    run_states: dict[str, tuple[dict[str, Any], SourceRef]] = {}
    if present:
        for rs_path in sorted(root.glob("*/run_state.json")):
            nb = rs_path.parent.name
            st = read_json(rs_path, res.issues)
            if not isinstance(st, dict):
                continue
            rs_src = SourceRef.of(rs_path)
            run_states[nb] = (st, rs_src)
            stages = st.get("stages") or {}
            hist = st.get("history") or {}
            base_tags = [t for t in hist if not (t.endswith("_dev") or t.endswith("_alerts"))]
            for tag in base_tags:
                rid = f"{nb}/{tag}"
                stage = stages.get(tag) or {}
                done = bool(stage.get("done"))
                rows = hist.get(tag) or []
                run = RunRecord(
                    id=rid,
                    model_id=None,
                    kind=_kind_of(tag),
                    title=f"{nb} · {tag}",
                    status="completed" if done else ("in_progress" if rows else "pending"),
                    series=series_from_rows(rows),
                    sources=[rs_src],
                )
                run.series += series_from_rows(hist.get(f"{tag}_dev") or [], prefix="dev.")
                run.events = [
                    {"step": r.get("step"), "type": "alert", "alerts": r.get("alerts")}
                    for r in hist.get(f"{tag}_alerts") or []
                ]
                if not done and rows:
                    run.notes.append(
                        "not marked done in run_state.json: still running, interrupted, or stopped on budget"
                    )
                for k in ("steps", "steps_completed", "step", "n_train"):
                    if is_number(stage.get(k)):
                        run.summary.append(Metric(name=k, value=stage[k], provenance="file", source=rs_src))
                runs[rid] = run
            for ev_path in sorted((rs_path.parent / "eval").glob("*.jsonl")):
                erec = _eval_record(ev_path, nb, res)
                if erec:
                    evals.append(erec)

    # ---- models from the catalog
    for m in catalog.get("models", []):
        card = catalog["base_models"][m["base"]]
        rec = ModelRecord(
            id=m["id"],
            name=m["name"],
            family=card["family"],
            backend=None,
            status="pending",
            description=m.get("description", ""),
            base_model=card["tinker_id"],
            parent=m.get("parent"),
            architecture={
                "type": card["arch"],
                "renderer": card["renderer"],
                "context": card.get("context"),
                "adapter": m.get("adapter", "LoRA" if m.get("checkpoint") or m.get("run_state") else None),
            },
            tags=list(m.get("tags", [])),
            serving={
                "tinker_base_model": card["tinker_id"],
                "renderer": card["renderer"],
                "prices_usd_per_mtok": card.get("prices"),
                "prices_retrieved": catalog.get("prices_retrieved"),
                "price_key": m["base"],
            },
        )
        sampler_path: str | None = None
        saved: str | None = None
        src: SourceRef | None = None  # where the checkpoint path was read
        ttl: float | None = m.get("ttl_days")
        if m.get("is_base"):
            sampler_path = None
            rec.status = "available"
            rec.notes.append(
                "Base weights served by Tinker; availability is checked live by the preflight command."
            )
        elif ck := m.get("checkpoint"):
            entry = reg["checkpoints"].get(ck)
            if entry:
                sampler_path, saved, src = (
                    entry.get("path"),
                    entry.get("saved"),
                    origin.get(f"checkpoints:{ck}"),
                )
        elif rsref := m.get("run_state"):
            nb, stage_name, field_name = rsref["notebook"], rsref["stage"], rsref["field"]
            if nb in run_states:
                stage = (run_states[nb][0].get("stages") or {}).get(stage_name) or {}
                if stage.get(field_name):
                    sampler_path, saved, src = stage[field_name], stage.get("finished"), run_states[nb][1]
        if sampler_path:
            art = Artifact(
                kind="sampler_checkpoint", location=sampler_path, source=src, saved=saved, ttl_days=ttl
            )
            t0 = _parse_time(saved)
            rec.status = "available"
            if ttl is not None:
                if t0 is None:
                    rec.status = "possibly_expired"
                    rec.notes.append(f"Checkpoint saved with a {ttl}-day TTL but its save time is unknown.")
                else:
                    exp = t0 + dt.timedelta(days=ttl)
                    art.expires = exp.strftime("%Y-%m-%dT%H:%M:%SZ")
                    if now > exp:
                        rec.status = "expired"
                        rec.notes.append(
                            f"TTL of {ttl} days elapsed on {art.expires}: Tinker has probably deleted it."
                        )
                    else:
                        rec.notes.append(
                            f"Expires {art.expires} (TTL {ttl} d). Extend it with "
                            "`orion-studio tinker-ttl` (free metadata call) if you need it longer."
                        )
            rec.artifacts.append(art)
            rec.serving["model_path"] = sampler_path
        elif not m.get("is_base"):
            rec.notes.append(
                m.get(
                    "pending_note",
                    "No checkpoint registered yet: the training notebook has not finished this stage.",
                )
            )
        if rec.status in ("available", "possibly_expired"):
            rec.backend = "tinker"

        # results keys written with registry.result(...) (benchmark summaries computed by the notebook)
        for rk in m.get("results", []):
            val = reg["results"].get(rk)
            if isinstance(val, dict):
                s = origin.get(f"results:{rk}")
                for bench, summ in val.items():
                    if isinstance(summ, dict) and is_number(summ.get("accuracy")):
                        rec.metrics.append(
                            Metric(
                                name=f"accuracy.{bench}",
                                value=float(summ["accuracy"]),
                                provenance="file",
                                source=s,
                                split="benchmark",
                                detail={
                                    "n": summ.get("n"),
                                    "ci95": summ.get("ci95"),
                                    "truncation_rate": summ.get("truncation_rate"),
                                    "registry_key": rk,
                                },
                            )
                        )
        for pat in m.get("runs", []):
            for rid, run in runs.items():
                if fnmatch.fnmatch(rid, pat):
                    run.model_id = rec.id
                    rec.runs.append(rid)
        for ev in evals:
            if any(fnmatch.fnmatch(ev.id, p) for p in m.get("evals", [])) and not any(
                fnmatch.fnmatch(ev.id, p) for p in m.get("evals_exclude", [])
            ):
                ev.model_id = rec.id
        res.models.append(rec)

    # ---- costs
    budgets = catalog.get("stage_budgets_usd", {})
    if present:
        for f in sorted((root / "ledger").glob("*.json")):
            d = read_json(f, res.issues)
            if isinstance(d, dict) and is_number(d.get("committed_usd")):
                res.costs.append(
                    CostRecord(
                        stage=f.stem,
                        committed_usd=float(d["committed_usd"]),
                        budget_usd=budgets.get(f.stem),
                        calls=int(d.get("calls", 0)),
                        failed_calls=int(d.get("failed_calls", 0)),
                        tokens=d.get("tokens", {}),
                        source=SourceRef.of(f),
                    )
                )
    res.runs += list(runs.values())
    res.evals += evals
    return res

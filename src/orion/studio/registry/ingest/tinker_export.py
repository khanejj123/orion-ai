"""Ingestor for ``<RUN_NAME>_export.zip`` written by the GPT-OSS-120B Tinker notebooks (toolkit v2.1).

Layout (the notebook's ``OUT`` folder, zipped by ``shutil.make_archive``)::

    run_state.json            {"model", "stages": {pilot_baseline, difficulty, pilot, sft, grpo, extra,
                               final_eval}, "checkpoints": {name: tinker://...}, "history": {tag: [rows]}}
    cost_ledger_shared.json   {"stages": {stage: {committed_usd, tokens, calls, failed_calls}}, ...}
    RESULTS.md                human summary (stage budgets are read from its "Spend" section)
    eval/<tag>.jsonl          per (item, sample): id, source, level, correct, tokens, truncated, no_box
    logs/*.csv, figures/*     derived from run_state.json (figures are exposed as-is)
    data/manifest.json        pool sizes, seed, contamination removed, pool hashes
    weights/                  optional LoRA adapters downloaded with ``tinker checkpoint download``

Model weights stay on Tinker: models are served remotely from their ``tinker://`` sampler path.
Training-state checkpoints (``.../weights/<name>``, written by ``save_state``) can resume training but
cannot be sampled: a model that only has one is ``state_only``.
"""

from __future__ import annotations

import datetime as dt
import re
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
    DatasetRecord,
    EvalRecord,
    IngestIssue,
    Metric,
    ModelRecord,
    RunRecord,
    SourceRef,
)

STAGE_ORDER = ("base", "pilot", "sft", "grpo")
ID_PREFIX = {"gpt-oss-120b": "gptoss-120b"}
DEFAULT_NAMES = {
    "base": "{family} (base)",
    "pilot": "{family} pilot (SFT smoke steps)",
    "sft": "{family} ORION SFT (RFT)",
    "grpo": "{family} ORION GRPO",
}
STATE_CKPT_TTL_DAYS = {"pilot-smoke-state": 7.0}  # notebooks: pilot 7 d, intermediate 30 d, finals none
INTERMEDIATE_TTL_DAYS = 30.0
PARENT = {"pilot": "base", "sft": "base", "grpo": "sft"}


def _parse_time(s: Any) -> dt.datetime | None:
    if not isinstance(s, str):
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            pass
    return None


def _stage_of_tag(tag: str) -> str | None:
    """Which model an eval tag belongs to: pilot_base_gsm8k -> base, final_sft_math500 -> sft ..."""
    t = tag.lower()
    for stage in ("grpo", "sft"):
        if re.search(rf"(^|_){stage}(_|$)", t):
            return stage
    if re.search(r"(^|_)base(_|$)", t):
        return "base"
    if "pilot" in t:
        return "pilot"
    return None


def eval_record_from_rows(
    eid: str, benchmark: str, rows: list[dict[str, Any]], src: SourceRef, extra: dict[str, Any]
) -> EvalRecord:
    n = len(rows)
    k = int(sum(int(bool(r.get("correct"))) for r in rows))
    by_source: dict[str, list[int]] = {}
    by_level: dict[str, list[int]] = {}
    for r in rows:
        c = int(bool(r.get("correct")))
        by_source.setdefault(str(r.get("source", "?")), []).append(c)
        if r.get("level") not in (None, 0, "0", ""):
            by_level.setdefault(str(r.get("level")), []).append(c)

    def summ(v: list[int]) -> dict[str, Any]:
        return {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v), "ci95": wilson(sum(v), len(v))}

    info = {
        **extra,
        "samples_per_item": max((int(r.get("sample", 0)) for r in rows), default=0) + 1,
        "unique_items": len({r.get("id") for r in rows}),
        "truncation_rate": sum(int(bool(r.get("truncated"))) for r in rows) / n,
        "no_answer_rate": sum(int(bool(r.get("no_box", r.get("no_answer")))) for r in rows) / n,
        "hedge_rate": sum(int(bool(r.get("hedge"))) for r in rows) / n,
        "mean_tokens": sum(float(r.get("tokens", 0)) for r in rows) / n,
        "by_source": {s: summ(v) for s, v in by_source.items()},
        "by_level": {lv: summ(v) for lv, v in sorted(by_level.items())},
        "stop_reasons": dict(Counter(str(r.get("stop_reason")) for r in rows)),
    }
    return EvalRecord(
        id=eid,
        model_id=None,
        benchmark=benchmark,
        n=n,
        correct=k,
        accuracy=k / n,
        ci95=wilson(k, n),
        extra=info,
        source=src,
    )


def _summary_metrics(prefix: str, summ: Any, src: SourceRef, split: str) -> list[Metric]:
    """Metrics from one notebook ``evaluate()`` summary dict (accuracy, ci95, n, rates)."""
    if not isinstance(summ, dict) or not is_number(summ.get("accuracy")):
        return []
    ci = summ.get("ci95")
    return [
        Metric(
            name=f"accuracy.{prefix}",
            value=float(summ["accuracy"]),
            provenance="file",
            source=src,
            split=split,
            detail={
                "n": summ.get("n"),
                "ci95": list(ci) if isinstance(ci, (list, tuple)) else ci,
                "truncation_rate": summ.get("truncation_rate"),
                "no_box_rate": summ.get("no_box_rate"),
                "mean_tokens": summ.get("mean_tokens"),
                "tag": summ.get("tag"),
            },
        )
    ]


def _budgets_from_results_md(path: Path) -> dict[str, float]:
    """``- pilot: $0.363 / $2.00`` lines of the notebook's RESULTS.md."""
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for m in re.finditer(
        r"^- (\w+): \$([\d.]+) / \$([\d.]+)", path.read_text(encoding="utf-8", errors="replace"), re.M
    ):
        out[m.group(1)] = float(m.group(3))
    return out


@register("tinker_export")
def ingest_tinker_export(spec: dict[str, Any], ctx: IngestContext) -> IngestResult:
    res = IngestResult()
    root = ctx.resolve(spec["path"])
    label = spec.get("label") or root.name
    rs_path = root / "run_state.json"
    if not rs_path.exists():
        res.issues.append(IngestIssue(str(root), "error", "run_state.json absent: not a Tinker export"))
        return res
    rs = read_json(rs_path, res.issues)
    if not isinstance(rs, dict):
        return res
    rs_src = SourceRef.of(rs_path)
    catalog = (
        yaml.safe_load(ctx.resolve(spec["catalog"]).read_text(encoding="utf-8"))
        if spec.get("catalog")
        else {}
    )
    base_id = str(rs.get("model", ""))
    cards = (catalog or {}).get("base_models", {})
    base_key = next((k for k, c in cards.items() if c.get("tinker_id") == base_id), None)
    card = cards.get(base_key, {}) if base_key else {}
    prefix = spec.get("id_prefix") or ID_PREFIX.get(base_key or "", slugify_model(base_id))
    names = {m["id"]: m["name"] for m in (catalog or {}).get("models", [])}
    family = card.get("family", base_id)
    stages: dict[str, Any] = rs.get("stages") or {}
    ckpts: dict[str, str] = {k: str(v) for k, v in (rs.get("checkpoints") or {}).items()}
    hist: dict[str, Any] = rs.get("history") or {}
    now = dt.datetime.now(dt.timezone.utc)
    tag = f"export:{label}"

    def new_model(stage: str) -> ModelRecord:
        mid = f"{prefix}-{stage}"
        rec = ModelRecord(
            id=mid,
            name=names.get(mid, DEFAULT_NAMES[stage].format(family=family)),
            family=family,
            backend=None,
            status="pending",
            base_model=base_id,
            parent=None if stage == "base" else f"{prefix}-{PARENT[stage]}",
            architecture={
                "type": card.get("arch", "remote model served by Tinker"),
                "renderer": card.get("renderer"),
                "context": card.get("context"),
                "adapter": None if stage == "base" else "LoRA (Tinker)",
            },
            tags=["tinker", stage, tag],
            serving={
                "tinker_base_model": base_id,
                "renderer": card.get("renderer", "harmony"),
                "renderer_name": "gpt_oss_low_reasoning"
                if card.get("renderer", "harmony") == "harmony"
                else None,
                "prices_usd_per_mtok": card.get("prices"),
                "prices_retrieved": (catalog or {}).get("prices_retrieved"),
                "price_key": base_key,
                "prompt_template": "orion_math",
            },
        )
        return rec

    models = {s: new_model(s) for s in STAGE_ORDER}

    # ---------------------------------------------------------------- base model (weights on Tinker)
    base = models["base"]
    base.status, base.backend = "available", "tinker"
    base.notes.append("Base weights are served by Tinker; nothing of the 120B model is stored locally.")
    pb = stages.get("pilot_baseline") or {}
    for bench, summ in pb.items():
        base.metrics += _summary_metrics(
            bench, summ, rs_src, split=f"pilot baseline (n={(summ or {}).get('n')})"
        )

    # ---------------------------------------------------------------- checkpoints -> models
    def attach_sampler(rec: ModelRecord, path: str, saved: str | None, ttl: float | None) -> None:
        art = Artifact(kind="sampler_checkpoint", location=path, source=rs_src, saved=saved, ttl_days=ttl)
        rec.artifacts.append(art)
        rec.serving["model_path"] = path
        rec.status, rec.backend = "available", "tinker"
        if ttl is not None and (t0 := _parse_time(saved)) is not None:
            exp = t0 + dt.timedelta(days=ttl)
            art.expires = exp.strftime("%Y-%m-%dT%H:%M:%SZ")
            if now > exp:
                rec.status, rec.backend = "expired", None

    def attach_state(rec: ModelRecord, key: str, path: str, saved: str | None) -> None:
        ttl = STATE_CKPT_TTL_DAYS.get(key, INTERMEDIATE_TTL_DAYS if re.search(r"step\d+", key) else None)
        art = Artifact(kind="state_checkpoint", location=path, source=rs_src, saved=saved, ttl_days=ttl)
        if ttl is not None and (t0 := _parse_time(saved)) is not None:
            art.expires = (t0 + dt.timedelta(days=ttl)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rec.artifacts.append(art)

    for stage in ("pilot", "sft", "grpo"):
        rec, st = models[stage], stages.get(stage) or {}
        saved = st.get("finished") if isinstance(st.get("finished"), str) else None
        sampler = st.get("sampler") or ckpts.get(f"{stage}-final-sampler")
        for key, path in ckpts.items():
            if key.startswith(f"{stage}-") and "sampler" not in key:
                attach_state(rec, key, path, saved)
        if sampler:
            attach_sampler(rec, str(sampler), saved, None)  # final samplers are saved with ttl=None
        elif rec.artifacts:
            expired = [a for a in rec.artifacts if (t := _parse_time(a.expires)) is not None and now > t]
            if len(expired) == len(rec.artifacts):
                rec.status = "expired"
                rec.notes.append(
                    "Every checkpoint of this stage has passed its TTL: Tinker has probably deleted it."
                )
            else:
                rec.status = "state_only"
                rec.notes.append(
                    "Only training-state checkpoints exist (save_state): they resume training but cannot be "
                    "sampled. A sampler checkpoint (save_weights_for_sampler) is needed to serve this stage."
                )
        if not st and not rec.artifacts:
            rec.notes.append(f"Stage '{stage}' has not run in this export.")
        for key in ("post_eval", "results"):
            for bench, summ in (st.get(key) or {}).items():
                rec.metrics += _summary_metrics(bench, summ, rs_src, split=f"{stage} {key}")
        for k in ("steps", "steps_completed", "step", "stop_reason"):
            if is_number(st.get(k)) or (k == "stop_reason" and isinstance(st.get(k), str)):
                rec.metrics.append(Metric(name=f"{stage}.{k}", value=st[k], provenance="file", source=rs_src))

    # final evaluation (per model, per benchmark)
    fe = stages.get("final_eval") or {}
    for key, val in (fe.get("results") or {}).items():
        if isinstance(val, dict) and is_number(val.get("accuracy")):
            stage = _stage_of_tag(str(val.get("tag", key))) or _stage_of_tag(str(key))
            bench = re.sub(r"^(final_)?(base|sft|grpo)_", "", str(key))
            if stage in models:
                models[stage].metrics += _summary_metrics(f"final.{bench}", val, rs_src, "final evaluation")
        elif isinstance(val, dict):  # {model: {bench: summ}}
            for bench, summ in val.items():
                stage = _stage_of_tag(str(key))
                if stage in models:
                    models[stage].metrics += _summary_metrics(
                        f"final.{bench}", summ, rs_src, "final evaluation"
                    )

    # ---------------------------------------------------------------- runs
    runs: dict[str, RunRecord] = {}
    for stage in ("pilot", "sft", "grpo"):
        st = stages.get(stage) or {}
        rows = hist.get(stage) or []
        if not st and not rows:
            continue
        done = bool(st.get("done"))
        run = RunRecord(
            id=f"{label}/{stage}",
            model_id=models[stage].id,
            kind=stage,
            title=f"{family} · {stage} ({label})",
            status="completed" if done else ("in_progress" if rows or st else "pending"),
            series=series_from_rows(rows),
            sources=[rs_src],
        )
        if stage == "grpo":
            run.series += series_from_rows(hist.get("grpo_dev") or [], prefix="dev.")
            run.events = [
                {"step": r.get("step"), "type": "alert", "alerts": r.get("alerts")}
                for r in hist.get("alerts") or []
            ]
            if st.get("stop_reason"):
                run.notes.append(f"stop reason: {st['stop_reason']}")
        if not done and (rows or st):
            run.notes.append("not marked done in run_state.json: running, interrupted, or stopped on budget")
        for k in ("steps", "steps_completed", "step"):
            if is_number(st.get(k)):
                run.summary.append(Metric(name=k, value=st[k], provenance="file", source=rs_src))
        if stage == "pilot":
            rates = (stages.get("difficulty") or {}).get("pass_rates") or {}
            vals = [float(v) for v in rates.values() if is_number(v)]
            if vals:
                run.summary.append(
                    Metric(
                        name="difficulty.items",
                        value=len(vals),
                        provenance="computed",
                        source=rs_src,
                        note="number of RL candidates with a measured pass rate (run_state.json)",
                    )
                )
                run.summary.append(
                    Metric(
                        name="difficulty.mean_pass_rate",
                        value=sum(vals) / len(vals),
                        provenance="computed",
                        source=rs_src,
                        note="mean of stages.difficulty.pass_rates in run_state.json",
                    )
                )
        models[stage].runs.append(run.id)
        runs[run.id] = run

    # ---------------------------------------------------------------- evals
    evals: list[EvalRecord] = []
    for p in sorted((root / "eval").glob("*.jsonl")) if (root / "eval").is_dir() else []:
        rows = read_jsonl(p, res.issues)
        if not rows:
            continue
        bench = re.sub(r"^(pilot_|final_)?(base|sft|grpo|pilot)_", "", p.stem)
        erec = eval_record_from_rows(
            f"{label}/{p.stem}", bench, rows, SourceRef.of(p), {"export": label, "tag": p.stem}
        )
        stage = _stage_of_tag(p.stem)
        if stage in models:
            erec.model_id = models[stage].id
        if "dev" in p.stem:
            erec.extra["split"] = "dev"
        evals.append(erec)

    # ---------------------------------------------------------------- costs
    lpath = root / "cost_ledger_shared.json"
    budgets = _budgets_from_results_md(root / "RESULTS.md")
    if lpath.exists() and isinstance(ledger := read_json(lpath, res.issues), dict):
        lsrc = SourceRef.of(lpath)
        for stage, d in (ledger.get("stages") or {}).items():
            if isinstance(d, dict) and is_number(d.get("committed_usd")):
                res.costs.append(
                    CostRecord(
                        stage=f"{stage}",
                        committed_usd=float(d["committed_usd"]),
                        budget_usd=budgets.get(stage),
                        calls=int(d.get("calls", 0)),
                        failed_calls=int(d.get("failed_calls", 0)),
                        tokens={base_id: d.get("tokens", {})},
                        source=lsrc,
                    )
                )

    # ---------------------------------------------------------------- datasets
    mpath = root / "data" / "manifest.json"
    if mpath.exists() and isinstance(man := read_json(mpath, res.issues), dict):
        msrc = SourceRef.of(mpath)
        roles = {"sft": "sft", "rl": "rl"}
        for pool, size in (man.get("pools") or {}).items():
            res.datasets.append(
                DatasetRecord(
                    id=f"{label}/{pool}",
                    name=pool,
                    role=roles.get(pool, "eval" if pool.startswith("eval") else "unknown"),
                    provenance="file",
                    source=msrc,
                    size=int(size) if is_number(size) else None,
                    detail={
                        "sha256_prefix": (man.get("sha256") or {}).get(pool),
                        "seed": man.get("seed"),
                        "export": label,
                    },
                    used_by=[
                        models[s].id
                        for s in ("sft", "grpo")
                        if roles.get(pool) == s or (pool == "rl" and s == "grpo")
                    ],
                )
            )
        if man.get("contamination_removed"):
            res.datasets.append(
                DatasetRecord(
                    id=f"{label}/decontamination",
                    name="decontamination (13-gram overlap with eval sets)",
                    role="mixed",
                    provenance="file",
                    source=msrc,
                    size=sum(
                        int(v)
                        for d in man["contamination_removed"].values()
                        for v in (d or {}).values()
                        if is_number(v)
                    ),
                    unit="items removed",
                    detail={"removed": man["contamination_removed"], "export": label},
                )
            )

    for stage in STAGE_ORDER:
        if stage == "pilot" and not stages.get("pilot") and not models["pilot"].artifacts:
            continue
        res.models.append(models[stage])
    res.runs += list(runs.values())
    res.evals += evals
    return res


def slugify_model(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.split("/")[-1].lower()).strip("-") or "tinker-model"

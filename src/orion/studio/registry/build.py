"""Build the registry snapshot from the configured sources.

The snapshot is a pure function of the files on disk (plus the claims and experiment specs): it is
rebuilt from scratch on every refresh, so there is no hidden state that could drift from the files.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from orion.studio import STUDIO_VERSION
from orion.studio.registry.ingest import INGESTORS, IngestContext, IngestResult
from orion.studio.schemas import (
    DatasetRecord,
    EvalRecord,
    ExperimentRecord,
    ImportRecord,
    IngestIssue,
    Metric,
    ModelRecord,
    RegistrySnapshot,
    RunRecord,
    utc_now,
)


@dataclass
class StudioConfig:
    path: Path
    root: Path
    sources: list[dict[str, Any]]
    claims: Path | None
    experiments_dir: Path | None
    snapshot_out: Path | None
    server: dict[str, Any] = field(default_factory=dict)
    inference: dict[str, Any] = field(default_factory=dict)
    imports_dir: Path | None = None
    tinker_catalog: Path | None = None
    data_configs_dir: Path | None = None


def load_config(path: str | Path) -> StudioConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = (path.parent / raw.get("root", ".")).resolve()

    def opt(key: str) -> Path | None:
        v = raw.get(key)
        return (root / v) if v else None

    return StudioConfig(
        path=path,
        root=root,
        sources=raw.get("sources", []),
        claims=opt("claims"),
        experiments_dir=opt("experiments_dir"),
        snapshot_out=opt("snapshot_out"),
        server=raw.get("server", {}),
        inference=raw.get("inference", {}),
        imports_dir=opt("imports_dir"),
        tinker_catalog=opt("tinker_catalog"),
        data_configs_dir=opt("data_configs_dir"),
    )


# ------------------------------------------------------------------ claims (values stated by a person)
def _matches(claimed: Any, measured: Any, rel_tol: float) -> bool:
    if isinstance(claimed, (int, float)) and isinstance(measured, (int, float)):
        if isinstance(claimed, float) and not float(claimed).is_integer():
            # compare at the precision the claim was stated with (e.g. 24.71 -> 2 decimals)
            decimals = len(repr(claimed).split(".")[1])
            return round(float(measured), decimals) == round(claimed, decimals)
        return math.isclose(float(claimed), float(measured), rel_tol=rel_tol, abs_tol=0.0)
    return str(claimed) == str(measured)


def apply_claims(models: list[ModelRecord], claims_file: Path, issues: list[IngestIssue]) -> None:
    raw = yaml.safe_load(claims_file.read_text(encoding="utf-8")) or {}
    by_id = {m.id: m for m in models}
    for c in raw.get("claims", []):
        model = by_id.get(c["model"])
        if model is None:
            issues.append(IngestIssue(str(claims_file), "warning", f"claim for unknown model {c['model']!r}"))
            continue
        for name, item in c["metrics"].items():
            value = item["value"] if isinstance(item, dict) else item
            compare_to = (item.get("compare_to") if isinstance(item, dict) else None) or [name]
            m = Metric(
                name=name,
                value=value,
                provenance="user_reported",
                unit=(item or {}).get("unit") if isinstance(item, dict) else None,
                note=f"{c.get('reported_by', 'user')} on {c.get('date', '?')}: "
                f"{c.get('context', '')}".strip(),
            )
            measured = [
                x for x in model.metrics if x.provenance in ("file", "computed") and x.name in compare_to
            ]
            file_measured = [x for x in measured if x.provenance == "file"]
            # the verdict comes from result files only; a computed value can support but never confirm
            if file_measured:
                ok = all(_matches(value, x.value, float(c.get("rel_tol", 0.0))) for x in file_measured)
                m.verification = "confirmed" if ok else "mismatch"
                m.detail = {
                    "checked_against": [
                        {"name": x.name, "value": x.value, "file": x.source.path if x.source else None}
                        for x in file_measured
                    ]
                }
                if not ok:
                    issues.append(
                        IngestIssue(
                            str(claims_file),
                            "warning",
                            f"{model.id}.{name}: reported {value} differs from result file(s)",
                        )
                    )
            else:
                m.verification = "unverified"
                comp = [x for x in measured if x.provenance == "computed"]
                if comp:
                    m.detail = {
                        "consistent_with_computed": all(_matches(value, x.value, 0.0) for x in comp),
                        "computed": [{"name": x.name, "value": x.value} for x in comp],
                    }
            model.metrics.append(m)


# ------------------------------------------------------------------ experiments
def load_experiments(
    folder: Path, issues: list[IngestIssue], catalog: Path | None = None, runs: list[RunRecord] | None = None
) -> list[ExperimentRecord]:
    from orion.studio.experiments.plan import apply_observed_matching, load_spec, plan_experiment

    out: list[ExperimentRecord] = []
    for f in sorted(folder.glob("*.yaml")):
        try:
            spec = apply_observed_matching(load_spec(f), runs or [])
            out.append(
                ExperimentRecord(
                    id=spec["id"],
                    title=spec["title"],
                    status=spec.get("status", "planned"),
                    spec_path=str(f),
                    arms=spec["arms"],
                    plan=plan_experiment(spec, catalog),
                    notes=spec.get("notes", []),
                )
            )
        except Exception as e:
            issues.append(IngestIssue(str(f), "error", f"invalid experiment spec: {type(e).__name__}: {e}"))
    return out


# ------------------------------------------------------------------ imports (artifacts/imports/*)
def discover_import_sources(cfg: StudioConfig) -> tuple[list[dict[str, Any]], list[ImportRecord]]:
    """One registry source per imported archive (``orion-studio import``), oldest first."""
    from orion.studio.importer import list_imports

    sources: list[dict[str, Any]] = []
    records: list[ImportRecord] = []
    if cfg.imports_dir is None:
        return sources, records
    catalog = cfg.tinker_catalog or next(
        (cfg.root / s["catalog"] for s in cfg.sources if s.get("catalog")), None
    )
    declared = {s.get("type"): s for s in cfg.sources}
    for folder, man in list_imports(cfg.imports_dir):
        kind = man.get("kind")
        spec: dict[str, Any] = {k: v for k, v in (declared.get(kind) or {}).items() if k != "path"}
        spec.update(type=kind, path=str(folder), import_slug=folder.name)
        if kind in ("tinker_export", "tinker_toolkit") and catalog is not None:
            spec["catalog"] = str(catalog)
            spec.setdefault("label", folder.name)
        sources.append(spec)
        records.append(
            ImportRecord(
                slug=folder.name,
                kind=str(kind),
                path=str(folder),
                imported_at=str(man.get("imported_at")),
                archive=man.get("archive", {}),
                files=len(man.get("files", [])),
                total_bytes=int(man.get("total_bytes", 0)),
                validation=man.get("validation", {}),
                detected=man.get("detected", {}),
                figures=list(man.get("figures", [])),
                documents=list(man.get("documents", [])),
            )
        )
    return sources, records


# ------------------------------------------------------------------ merging records with the same id
STATUS_RANK = {
    "available": 6,
    "possibly_expired": 5,
    "state_only": 4,
    "missing_artifacts": 3,
    "expired": 2,
    "pending": 0,
}
RUN_RANK = {"completed": 3, "in_progress": 2, "unknown": 1, "pending": 0}


def _merge_model(a: ModelRecord, b: ModelRecord) -> ModelRecord:
    """``b`` was ingested after ``a``. The record with the better status wins (ties: the later one);
    metrics, artifacts, runs and tags are united, the loser's notes are kept only if it was not pending."""
    win, lose = (b, a) if STATUS_RANK.get(b.status, 0) >= STATUS_RANK.get(a.status, 0) else (a, b)
    seen = {(m.name, m.provenance, m.split) for m in win.metrics}
    win.metrics += [m for m in lose.metrics if (m.name, m.provenance, m.split) not in seen]
    locs = {x.location for x in win.artifacts}
    win.artifacts += [x for x in lose.artifacts if x.location not in locs]
    win.runs += [r for r in lose.runs if r not in win.runs]
    win.tags += [t for t in lose.tags if t not in win.tags]
    if lose.status != "pending":
        win.notes += [n for n in lose.notes if n not in win.notes]
    win.serving = {**lose.serving, **win.serving}
    win.architecture = {**lose.architecture, **win.architecture}
    win.description = win.description or lose.description
    win.parent = win.parent or lose.parent
    return win


def _merge_run(a: RunRecord, b: RunRecord) -> RunRecord:
    win, lose = (b, a) if RUN_RANK.get(b.status, 0) >= RUN_RANK.get(a.status, 0) else (a, b)
    if not win.series:
        win.series = lose.series
    win.model_id = win.model_id or lose.model_id
    return win


def merge_by_id(
    models: list[ModelRecord], runs: list[RunRecord], issues: list[IngestIssue]
) -> tuple[list[ModelRecord], list[RunRecord]]:
    out_m: dict[str, ModelRecord] = {}
    for m in models:
        if m.id in out_m:
            out_m[m.id] = _merge_model(out_m[m.id], m)
            issues.append(
                IngestIssue("registry", "info", f"model {m.id!r} described by several sources: merged")
            )
        else:
            out_m[m.id] = m
    out_r: dict[str, RunRecord] = {}
    for r in runs:
        out_r[r.id] = _merge_run(out_r[r.id], r) if r.id in out_r else r
    return list(out_m.values()), list(out_r.values())


def _dedupe_evals(evals: list[EvalRecord]) -> list[EvalRecord]:
    out: dict[str, EvalRecord] = {}
    for e in evals:
        out[e.id] = e  # a later import of the same file wins
    return list(out.values())


# ------------------------------------------------------------------ declared data configs
def load_data_configs(folder: Path, issues: list[IngestIssue]) -> list[DatasetRecord]:
    out: list[DatasetRecord] = []
    for f in sorted(folder.glob("*.yaml")):
        try:
            d = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            out.append(
                DatasetRecord(
                    id=f"config/{d.get('name', f.stem)}",
                    name=str(d.get("name", f.stem)),
                    role="pretrain",
                    provenance="computed",
                    size=None,
                    unit="documents (cap per source)",
                    detail={
                        "config": str(f),
                        "sources": d.get("sources"),
                        "max_docs_per_source": d.get("max_docs_per_source"),
                        "dedup": {"minhash_threshold": d.get("minhash_threshold")},
                        "contamination_benchmarks": d.get("contamination_benchmarks"),
                        "allow_non_commercial": d.get("allow_non_commercial"),
                        "out_dir": d.get("out_dir"),
                    },
                    notes=[
                        "Declared pipeline configuration (not built yet): run `orion-data --config "
                        f"{f.as_posix()}` with Hugging Face access to produce it."
                    ],
                )
            )
        except Exception as e:
            issues.append(IngestIssue(str(f), "error", f"invalid data config: {type(e).__name__}: {e}"))
    return out


def build_registry(cfg: StudioConfig, write: bool = True) -> RegistrySnapshot:
    ctx = IngestContext(root=cfg.root)
    total = IngestResult()
    import_sources, import_records = discover_import_sources(cfg)
    for spec in [*cfg.sources, *import_sources]:
        fn = INGESTORS.get(spec.get("type", ""))
        if fn is None:
            total.issues.append(
                IngestIssue(str(cfg.path), "error", f"unknown source type {spec.get('type')!r}")
            )
            continue
        try:
            total.extend(fn(spec, ctx))
        except Exception as e:  # one broken source must not hide the others
            total.issues.append(IngestIssue(str(spec.get("path")), "error", f"{type(e).__name__}: {e}"))
    for rec in import_records:
        for err in rec.validation.get("errors", []):
            total.issues.append(IngestIssue(f"import:{rec.slug}", "error", err))
        for w in rec.validation.get("warnings", []):
            total.issues.append(IngestIssue(f"import:{rec.slug}", "warning", w))
    if import_sources:
        # an import replaces the "folder absent" notice of the declared source of the same kind
        kinds = {s["type"] for s in import_sources}
        total.issues = [
            i
            for i in total.issues
            if not (
                i.level == "info"
                and "absent" in i.message
                and any(k.split("_")[0] in i.message.lower() for k in kinds)
            )
        ]
    models, runs = merge_by_id(total.models, total.runs, total.issues)
    if cfg.claims and cfg.claims.exists():
        apply_claims(models, cfg.claims, total.issues)
    snap = RegistrySnapshot(
        built_at=utc_now(),
        studio_version=STUDIO_VERSION,
        models=models,
        runs=runs,
        evals=_dedupe_evals(total.evals),
        costs=total.costs,
        datasets=total.datasets,
        imports=import_records,
        issues=total.issues,
    )
    if cfg.data_configs_dir and cfg.data_configs_dir.is_dir():
        snap.datasets += load_data_configs(cfg.data_configs_dir, snap.issues)
    if cfg.experiments_dir and cfg.experiments_dir.is_dir():
        catalog = cfg.tinker_catalog or next(
            (cfg.root / s["catalog"] for s in cfg.sources if s.get("catalog")), None
        )
        snap.experiments = load_experiments(cfg.experiments_dir, snap.issues, catalog, snap.runs)
    if write and cfg.snapshot_out:
        cfg.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = cfg.snapshot_out.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap.to_dict(), indent=2, default=str), encoding="utf-8")
        tmp.replace(cfg.snapshot_out)
    return snap

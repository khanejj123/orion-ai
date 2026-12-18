"""Ingestor for the output folder of ``ORION_01_Overnight_Kaggle`` (``/kaggle/working/orion_scratch``).

Files written by the notebook and read here (all optional; absent -> pending / missing):

* ``metrics.json``  final report: test_loss, test_perplexity, parameters, tokens_seen, ...
* ``history.json``  per-step rows: train_loss, grad_norm, lr, elapsed_s, tokens_seen
                    (+ val_loss, tokens_per_sec, peak_mem_GB at eval steps)
* ``data_stats.json`` cleaned corpus statistics per split
* ``best.pt`` / ``last.pt`` full checkpoints (model, optimizer, config, history...)
* ``orion_weights.pt`` state_dict only
* ``tokenizer.json`` the BPE tokenizer
* ``loss.png`` the notebook's loss figure

Checkpoints are opened with ``torch.load(weights_only=True, mmap=True)`` only to read the config and
count parameters from the actual tensors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from orion.studio.arch.nb01 import NB01Config, count_params, infer_config
from orion.studio.registry.ingest.base import (
    IngestContext,
    IngestResult,
    file_metric,
    read_json,
    register,
    series_from_rows,
)
from orion.studio.schemas import Artifact, IngestIssue, Metric, ModelRecord, RunRecord, SourceRef

METRIC_UNITS = {
    "test_loss": "nats/token",
    "test_perplexity": None,
    "parameters": "params",
    "tokens_seen": "tokens",
    "train_tokens": "tokens",
    "optimizer_steps_completed": "steps",
    "best_step": "step",
    "planned_steps": "steps",
}
WEIGHT_FILES = ("orion_weights.pt", "best.pt", "last.pt")


def _load_checkpoint_meta(
    path: Path, spec_cfg: dict[str, Any], issues: list[IngestIssue]
) -> tuple[NB01Config | None, int | None, dict[str, Any]]:
    import torch

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as e:
        issues.append(IngestIssue(str(path), "error", f"cannot open checkpoint ({type(e).__name__}: {e})"))
        return None, None, {}
    sd = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    meta: dict[str, Any] = {}
    if isinstance(obj, dict) and "model" in obj:
        meta = {k: obj.get(k) for k in ("step", "steps_total", "best") if k in obj}
    n_params = int(sum(v.numel() for v in sd.values()))
    try:
        if isinstance(obj, dict) and isinstance(obj.get("config"), dict):
            cfg = NB01Config.from_dict(obj["config"])
        else:
            cfg = infer_config(
                sd, heads=int(spec_cfg.get("heads", 6)), context=int(spec_cfg.get("context", 256))
            )
    except Exception as e:
        issues.append(IngestIssue(str(path), "error", f"cannot determine architecture ({e})"))
        cfg = None
    return cfg, n_params, meta


@register("scratch_nb01")
def ingest_scratch_nb01(spec: dict[str, Any], ctx: IngestContext) -> IngestResult:
    res = IngestResult()
    mid = spec.get("id", "orion-scratch-nb01")
    folder = ctx.resolve(spec["path"])
    declared = NB01Config.from_dict(spec.get("declared_config", {}))
    model = ModelRecord(
        id=mid,
        name=spec.get("name", "ORION Transformer (from scratch)"),
        family="orion-scratch",
        backend=None,
        status="pending",
        description=spec.get("description", ""),
        architecture={
            "type": "decoder-only Transformer (ORION_01 notebook)",
            "rope": "interleaved pairs, theta 1e4",
            "attention": "GQA, causal SDPA",
            "mlp": "SwiGLU",
            "norm": "RMSNorm (pre-norm)",
            "embeddings": "tied",
            "config": declared.to_dict(),
            "config_source": "declared (notebook defaults)",
        },
        tags=["from-scratch", "wikitext-103", "pretraining"],
    )
    run = RunRecord(
        id=f"{mid}/pretrain",
        model_id=mid,
        kind="pretrain",
        status="pending",
        title="Pre-training on WikiText-103 (Kaggle)",
    )
    model.runs.append(run.id)
    model.metrics.append(
        Metric(
            name="parameters",
            value=count_params(declared),
            provenance="computed",
            unit="params",
            note="analytic count for the notebook's declared config; "
            "the count from the weight file is added when ingested",
        )
    )
    res.models.append(model)
    res.runs.append(run)

    if not folder.is_dir():
        model.notes.append(
            f"No result folder at {folder}. Download /kaggle/working/orion_scratch "
            f"(or the Kaggle output) there, then refresh the registry."
        )
        res.issues.append(IngestIssue(str(folder), "info", "scratch result folder absent: model pending"))
        return res

    # ---- final report
    mpath = folder / "metrics.json"
    if mpath.exists() and (report := read_json(mpath, res.issues)) is not None:
        src = SourceRef.of(mpath)
        for k, v in report.items():
            model.metrics.append(
                file_metric(
                    k, v, src, unit=METRIC_UNITS.get(k), split="test" if k.startswith("test_") else None
                )
            )
        run.summary += [m for m in model.metrics if m.provenance == "file"]
        run.sources.append(src)
        run.status = "completed"

    # ---- training curves
    hpath = folder / "history.json"
    if hpath.exists() and (hist := read_json(hpath, res.issues)) is not None:
        if isinstance(hist, list):
            run.series = series_from_rows(hist)
            run.series += series_from_rows(
                hist, x_key="tokens_seen", prefix="by_tokens.", skip=("step", "elapsed_s", "lr", "grad_norm")
            )
            run.sources.append(SourceRef.of(hpath))
            if run.status == "pending":
                run.status = "in_progress"
                run.notes.append(
                    "history.json present but no metrics.json: run unfinished or section 7 not run"
                )
        else:
            res.issues.append(IngestIssue(str(hpath), "error", "history.json is not a list of rows"))

    dpath = folder / "data_stats.json"
    if dpath.exists() and (stats := read_json(dpath, res.issues)) is not None:
        src = SourceRef.of(dpath)
        for split, d in stats.items():
            for k, v in (d or {}).items():
                run.summary.append(file_metric(f"data.{k}", v, src, split=split))
        run.sources.append(src)

    # ---- artifacts
    weights = next((folder / f for f in WEIGHT_FILES if (folder / f).exists()), None)
    for f in WEIGHT_FILES:
        p = folder / f
        if p.exists():
            model.artifacts.append(
                Artifact(
                    kind="weights" if f == "orion_weights.pt" else "full_checkpoint",
                    location=str(p),
                    source=SourceRef.of(p),
                )
            )
    tok = folder / "tokenizer.json"
    if tok.exists():
        model.artifacts.append(Artifact(kind="tokenizer", location=str(tok), source=SourceRef.of(tok)))
    if (folder / "loss.png").exists():
        model.artifacts.append(Artifact(kind="figure", location=str(folder / "loss.png")))

    if weights is not None:
        # prefer a full checkpoint for the config (it stores it); weights-only file otherwise
        cfg_src = next((folder / f for f in ("best.pt", "last.pt") if (folder / f).exists()), weights)
        cfg, n_params, meta = _load_checkpoint_meta(cfg_src, spec.get("declared_config", {}), res.issues)
        if cfg is not None:
            model.architecture["config"] = cfg.to_dict()
            model.architecture["config_source"] = cfg_src.name
            comp = model.metric("parameters", "computed")
            if comp is not None:  # analytic count now uses the checkpoint's own config, not the declared one
                comp.value = count_params(cfg)
                comp.note = f"analytic count for the config stored in {cfg_src.name}"
            if n_params is not None:
                model.metrics.append(
                    file_metric(
                        "parameters_in_weights",
                        n_params,
                        SourceRef.of(cfg_src),
                        unit="params",
                        detail_note="sum of tensor sizes in the checkpoint",
                    )
                )
            if meta:
                model.architecture["checkpoint_meta"] = meta
        model.serving = {
            "weights": str(weights),
            "config_checkpoint": str(cfg_src),
            "tokenizer": str(tok) if tok.exists() else None,
            "heads": int(spec.get("declared_config", {}).get("heads", 6)),
            "context": int(spec.get("declared_config", {}).get("context", 256)),
        }
    if weights is not None and tok.exists():
        model.status, model.backend = "available", "scratch_torch"
    elif model.artifacts or run.status != "pending":
        model.status = "missing_artifacts"
        missing = [
            n
            for n, ok in (("weights (.pt)", weights is not None), ("tokenizer.json", tok.exists()))
            if not ok
        ]
        model.notes.append("Not servable yet, missing: " + ", ".join(missing))
    return res

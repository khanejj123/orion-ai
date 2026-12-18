"""Ingestor for the output folder of ``ORION_02_Overnight_QLoRA`` (``/kaggle/working/orion_qlora``).

Files written by the notebook (all optional; absent -> pending / missing)::

    adapter/                   LoRA adapter (adapter_config.json, adapter_model.safetensors) + tokenizer
    comparison.json            {base_model, train_rows, validation_rows, baseline, adapted, accuracy_delta, …}
    baseline_metrics.json      {n, accuracy, seconds}   (GSM8K held-out subset, greedy, before training)
    adapted_metrics.json       same after QLoRA
    baseline_predictions.json  [{question, generated, gold, pred, correct}]   (item level)
    adapted_predictions.json
    training_history.json      Trainer.state.log_history (loss / eval_loss / learning_rate per step)
    split_sizes.json           {train, validation, test}
    loss.png

The adapter is served by the ``hf_local`` backend on top of the base model (downloaded from the Hub).
Training used a 4-bit (NF4) base; serving on CPU uses the unquantised base, so outputs can differ
slightly from the notebook's evaluation.
"""

from __future__ import annotations

from typing import Any

from orion.studio.importer import qlora_adapter_dir
from orion.studio.registry.ingest.base import (
    IngestContext,
    IngestResult,
    is_number,
    read_json,
    register,
    series_from_rows,
    wilson,
)
from orion.studio.schemas import (
    Artifact,
    DatasetRecord,
    EvalRecord,
    IngestIssue,
    Metric,
    ModelRecord,
    RunRecord,
    SourceRef,
)

DEFAULT_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
GSM8K_SYSTEM = (
    "Solve the math problem. Show your calculation, then give the final number on a line starting with ####."
)


@register("qlora_nb02")
def ingest_qlora_nb02(spec: dict[str, Any], ctx: IngestContext) -> IngestResult:
    res = IngestResult()
    folder = ctx.resolve(spec["path"])
    mid = spec.get("id", "orion-qlora-gsm8k")
    base_id = spec.get("base_id", "qwen2.5-0.5b-instruct")
    rec = ModelRecord(
        id=mid,
        name=spec.get("name", "ORION QLoRA (GSM8K)"),
        family="orion-qlora",
        backend=None,
        status="pending",
        description=spec.get(
            "description",
            "QLoRA fine-tune (r=16, alpha=32, all projections) of Qwen2.5-0.5B-Instruct on GSM8K.",
        ),
        base_model=DEFAULT_BASE,
        parent=base_id,
        architecture={
            "type": "LoRA adapter on a Hugging Face causal LM",
            "training": "QLoRA (4-bit NF4 base)",
        },
        tags=["qlora", "lora", "gsm8k", "local"],
    )
    run = RunRecord(
        id=f"{mid}/sft", model_id=mid, kind="sft", status="pending", title="QLoRA fine-tuning on GSM8K"
    )
    rec.runs.append(run.id)
    res.models.append(rec)
    res.runs.append(run)
    if not folder.is_dir():
        rec.notes.append(
            f"No result folder at {folder}. Import the Kaggle output of ORION_02 "
            "(`orion-studio import orion_qlora.zip`), then refresh."
        )
        res.issues.append(IngestIssue(str(folder), "info", "QLoRA result folder absent: model pending"))
        return res

    # ---- comparison + per-tag metrics
    comp_path = folder / "comparison.json"
    comp = read_json(comp_path, res.issues) if comp_path.exists() else None
    if isinstance(comp, dict):
        src = SourceRef.of(comp_path)
        rec.base_model = str(comp.get("base_model") or DEFAULT_BASE)
        for tag, target in (("baseline", base_id), ("adapted", mid)):
            m = comp.get(tag)
            if isinstance(m, dict) and is_number(m.get("accuracy")):
                metric = Metric(
                    name=f"accuracy.gsm8k.{tag}",
                    value=float(m["accuracy"]),
                    provenance="file",
                    source=src,
                    split=f"GSM8K held-out subset (n={m.get('n')})",
                    detail={"n": m.get("n"), "evaluated_model": target, "seconds": m.get("seconds")},
                )
                rec.metrics.append(metric)
        if is_number(comp.get("accuracy_delta")):
            rec.metrics.append(
                Metric(
                    name="accuracy_delta.gsm8k",
                    value=float(comp["accuracy_delta"]),
                    provenance="file",
                    source=src,
                )
            )
        for k in ("train_rows", "validation_rows"):
            if is_number(comp.get(k)):
                run.summary.append(Metric(name=k, value=comp[k], provenance="file", source=src))
        run.sources.append(src)
        run.status = "completed"
    else:
        for tag in ("baseline", "adapted"):
            p = folder / f"{tag}_metrics.json"
            if (
                p.exists()
                and isinstance(m := read_json(p, res.issues), dict)
                and is_number(m.get("accuracy"))
            ):
                rec.metrics.append(
                    Metric(
                        name=f"accuracy.gsm8k.{tag}",
                        value=float(m["accuracy"]),
                        provenance="file",
                        source=SourceRef.of(p),
                        split=f"GSM8K held-out subset (n={m.get('n')})",
                        detail={"n": m.get("n")},
                    )
                )

    # ---- item-level predictions -> evaluation records (accuracy recomputed, Wilson CI)
    for tag, target in (("baseline", base_id), ("adapted", mid)):
        p = folder / f"{tag}_predictions.json"
        if not p.exists():
            continue
        rows = read_json(p, res.issues)
        if not isinstance(rows, list) or not rows:
            continue
        n = len(rows)
        k = sum(int(bool(r.get("correct"))) for r in rows)
        res.evals.append(
            EvalRecord(
                id=f"{mid}/{tag}_gsm8k",
                model_id=target,
                benchmark="gsm8k",
                n=n,
                correct=k,
                accuracy=k / n,
                ci95=wilson(k, n),
                extra={
                    "protocol": "greedy, max 256 new tokens, '####' answer, 4-bit base (notebook ORION_02)",
                    "no_answer_rate": sum(int(r.get("pred") in (None, "None")) for r in rows) / n,
                    "samples_per_item": 1,
                    "unique_items": n,
                },
                source=SourceRef.of(p),
            )
        )

    # ---- training curves
    hpath = folder / "training_history.json"
    if hpath.exists() and isinstance(hist := read_json(hpath, res.issues), list):
        run.series = series_from_rows(hist, skip=("epoch",))
        run.sources.append(SourceRef.of(hpath))
        if run.status == "pending":
            run.status = "in_progress"

    # ---- dataset splits
    spath = folder / "split_sizes.json"
    if spath.exists() and isinstance(splits := read_json(spath, res.issues), dict):
        ssrc = SourceRef.of(spath)
        for split, size in splits.items():
            res.datasets.append(
                DatasetRecord(
                    id=f"{mid}/gsm8k-{split}",
                    name=f"GSM8K {split} (QLoRA run)",
                    role="eval" if split == "test" else "sft",
                    provenance="file",
                    source=ssrc,
                    size=int(size) if is_number(size) else None,
                    detail={"hf_dataset": "openai/gsm8k", "config": "main"},
                    used_by=[mid],
                )
            )

    # ---- artifacts / serving
    ad = qlora_adapter_dir(folder)
    if ad is not None:
        for f in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
            if (ad / f).exists():
                rec.artifacts.append(
                    Artifact(
                        kind="lora_adapter" if "model" in f else "other",
                        location=str(ad / f),
                        source=SourceRef.of(ad / f),
                    )
                )
        cfg = read_json(ad / "adapter_config.json", res.issues)
        if isinstance(cfg, dict):
            rec.base_model = str(cfg.get("base_model_name_or_path") or rec.base_model)
            rec.architecture["lora"] = {
                k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules")
            }
    if (folder / "loss.png").exists():
        rec.artifacts.append(Artifact(kind="figure", location=str(folder / "loss.png")))
    has_weights = ad is not None and any(
        (ad / f).exists() for f in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if has_weights:
        rec.status, rec.backend = "available", "hf_local"
        rec.serving = {
            "hf_model": rec.base_model,
            "adapter": str(ad),
            "chat": True,
            "system_prompt": GSM8K_SYSTEM,
            "prompt_template": "gsm8k_qlora",
        }
        rec.notes.append(
            "Served on CPU on the unquantised base (training used a 4-bit NF4 base): outputs may differ "
            "slightly from the notebook's evaluation. The base model is downloaded from the Hub on first use."
        )
    elif rec.metrics or run.status != "pending":
        rec.status = "missing_artifacts"
        rec.notes.append("Metrics present but no adapter weights: not servable.")
    return res

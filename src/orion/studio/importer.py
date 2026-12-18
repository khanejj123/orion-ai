"""Import of exported training archives (ZIP) into ``artifacts/imports/<slug>/``.

The importer never trusts an archive:

* member paths are checked (no absolute path, drive letter, ``..`` or symlink) before anything is
  written, and extraction counts the bytes actually written (zip-bomb guard);
* the archive kind is detected from its file layout, then its contents are validated (JSON parses,
  checkpoints open with ``weights_only=True``, tokenizer loads, adapter headers are read);
* the result is written to a temporary folder and renamed atomically, with an
  ``import_manifest.json`` recording the archive sha256, every file's sha256 and the validation.

Supported kinds (``detect_kind``):

``tinker_export``   ``<RUN_NAME>_export.zip`` from the GPT-OSS-120B Tinker notebooks (toolkit v2.1):
                    run_state.json, cost_ledger_shared.json, RESULTS.md, eval/, logs/, figures/, data/.
                    Model weights stay on Tinker (``tinker://`` paths); nothing large is expected.
``tinker_toolkit``  a copy of the shared ``ORION_TINKER`` Drive folder (registry/, ledger/, <nb>/).
``qlora_nb02``      output of ``ORION_02_Overnight_QLoRA`` (adapter/, comparison.json, *_metrics.json).
``scratch_nb01``    output of ``ORION_01_Overnight_Kaggle`` (metrics.json, history.json, tokenizer.json, .pt).

The registry discovers every ``artifacts/imports/*/import_manifest.json`` on each refresh.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST = "import_manifest.json"
MANIFEST_VERSION = 1
DEFAULT_MAX_TOTAL_BYTES = 40 * 2**30  # 40 GiB uncompressed
DEFAULT_MAX_FILES = 50_000
MAX_RATIO = 250  # uncompressed / compressed, for members larger than 50 MiB
SKIP_PARTS = {"__MACOSX", ".DS_Store", "Thumbs.db", ".ipynb_checkpoints"}
FIGURE_EXT = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}
DOCUMENT_NAMES = {"RESULTS.md", "README.md", "REPORT.md"}


class ImportError_(RuntimeError):  # noqa: N801 - avoid shadowing the builtin ImportError
    """The archive was rejected; nothing was written."""


@dataclass
class ImportOutcome:
    slug: str
    path: Path
    kind: str
    manifest: dict[str, Any]
    already_imported: bool = False


@dataclass
class _Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    detected: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": not self.errors, "errors": self.errors, "warnings": self.warnings}


# ---------------------------------------------------------------------------------------- helpers
def sha256_path(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._").lower()
    return s[:80] or "import"


def _member_name(info: zipfile.ZipInfo) -> str | None:
    """Normalised relative POSIX path of a member, ``None`` for directories / skipped files.

    Raises ``ImportError_`` for anything that could escape the destination folder."""
    raw = info.filename.replace("\\", "/")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ImportError_(f"absolute path in archive: {info.filename!r}")
    parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ImportError_(f"path traversal in archive: {info.filename!r}")
    mode = info.external_attr >> 16
    if mode and stat.S_ISLNK(mode):
        raise ImportError_(f"symbolic link in archive: {info.filename!r}")
    if info.is_dir() or not parts or any(p in SKIP_PARTS for p in parts):
        return None
    return "/".join(parts)


def _common_root(names: list[str]) -> str:
    """A single top-level folder wrapping everything (e.g. ``orion_scratch/...``) is stripped."""
    tops = {n.split("/", 1)[0] for n in names}
    if len(tops) == 1 and all("/" in n for n in names):
        return next(iter(tops)) + "/"
    return ""


def detect_kind(names: list[str]) -> str | None:
    """Archive kind from relative member paths (the common root already stripped)."""
    s = set(names)
    top = {n for n in s if "/" not in n}
    if "run_state.json" in top and (
        {"cost_ledger_shared.json", "RESULTS.md"} & top or any(n.startswith("eval/") for n in s)
    ):
        return "tinker_export"
    if any(re.match(r"^registry/[^/]+\.json$", n) for n in s) or (
        any(re.match(r"^ledger/[^/]+\.json$", n) for n in s)
        and any(re.match(r"^[^/]+/run_state\.json$", n) for n in s)
    ):
        return "tinker_toolkit"
    if (
        "adapter/adapter_config.json" in s
        or "adapter_config.json" in top
        or "comparison.json" in top
        or {"baseline_metrics.json", "adapted_metrics.json"} & top
    ):
        return "qlora_nb02"
    if {"metrics.json", "history.json", "tokenizer.json", "orion_weights.pt", "best.pt", "last.pt"} & top:
        return "scratch_nb01"
    return None


def _read_json(path: Path, v: _Validation, required: bool = False) -> Any:
    if not path.exists():
        if required:
            v.errors.append(f"missing {path.name}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        v.errors.append(f"{path.name}: unreadable JSON ({type(e).__name__}: {e})")
        return None


def _count_jsonl(path: Path, v: _Validation) -> int:
    n = bad = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
            n += 1
        except Exception:
            bad += 1
    if bad:
        v.warnings.append(f"{path.name}: {bad} unparseable line(s)")
    return n


# ---------------------------------------------------------------------------------- validators
def _validate_tinker_export(root: Path, v: _Validation) -> None:
    rs = _read_json(root / "run_state.json", v, required=True)
    if isinstance(rs, dict):
        if "model" not in rs or "stages" not in rs:
            v.errors.append("run_state.json has no 'model'/'stages': not a toolkit v2.1 export")
        stages = rs.get("stages") or {}
        v.detected["base_model"] = rs.get("model")
        v.detected["stages"] = {
            k: ("done" if (val or {}).get("done") else "present")
            for k, val in stages.items()
            if isinstance(val, dict)
        }
        ck = rs.get("checkpoints") or {}
        bad = [k for k, p in ck.items() if not str(p).startswith("tinker://")]
        if bad:
            v.warnings.append(f"checkpoints without a tinker:// path: {bad}")
        v.detected["remote_checkpoints"] = len(ck)
        for name in ("sft", "grpo"):
            st = stages.get(name) or {}
            if st.get("sampler"):
                v.detected[f"{name}_sampler"] = True
    ledger = _read_json(root / "cost_ledger_shared.json", v)
    if isinstance(ledger, dict):
        v.detected["ledger_usd"] = round(
            sum(float((s or {}).get("committed_usd", 0)) for s in (ledger.get("stages") or {}).values()), 6
        )
    evals = sorted((root / "eval").glob("*.jsonl")) if (root / "eval").is_dir() else []
    v.detected["eval_files"] = {p.stem: _count_jsonl(p, v) for p in evals}
    _read_json(root / "data" / "manifest.json", v)
    if (root / "weights").is_dir():
        v.detected["downloaded_lora_weights"] = True
        v.warnings.append(
            "weights/ contains LoRA adapters downloaded from Tinker; the 120B base is never stored locally"
        )


def _validate_scratch(root: Path, v: _Validation) -> None:
    metrics = _read_json(root / "metrics.json", v)
    if isinstance(metrics, dict):
        v.detected["metrics"] = {
            k: metrics[k]
            for k in ("parameters", "tokens_seen", "test_loss", "test_perplexity")
            if k in metrics
        }
    hist = _read_json(root / "history.json", v)
    if hist is not None and not isinstance(hist, list):
        v.errors.append("history.json is not a list of rows")
    elif isinstance(hist, list):
        v.detected["history_rows"] = len(hist)
    vocab_tok: int | None = None
    if (root / "tokenizer.json").exists():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(root / "tokenizer.json"))
            vocab_tok = tok.get_vocab_size()
            v.detected["tokenizer_vocab"] = vocab_tok
            if tok.token_to_id("[EOS]") is None:
                v.warnings.append("tokenizer has no [EOS] token (not the ORION_01 tokenizer?)")
        except Exception as e:
            v.errors.append(f"tokenizer.json does not load ({type(e).__name__}: {e})")
    else:
        v.warnings.append("no tokenizer.json: the model cannot be served")
    weights = [f for f in ("best.pt", "last.pt", "orion_weights.pt") if (root / f).exists()]
    if not weights:
        v.warnings.append("no weight file (.pt): metrics only, the model cannot be served")
    cfg_from_ckpt = None
    for f in weights:  # full checkpoints first: they carry the config the weights-only file needs
        try:
            import torch

            from orion.studio.arch.nb01 import NB01Config, infer_config

            obj = torch.load(root / f, map_location="cpu", weights_only=True, mmap=True)
            sd = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
            n = int(sum(t.numel() for t in sd.values()))
            if isinstance(obj, dict) and isinstance(obj.get("config"), dict):
                cfg = NB01Config.from_dict(obj["config"])
                cfg_from_ckpt = cfg_from_ckpt or cfg
            else:
                cfg = cfg_from_ckpt or infer_config(sd, heads=6, context=256)
            v.detected[f"{f}:parameters"] = n
            v.detected[f"{f}:config"] = cfg.to_dict()
            if vocab_tok is not None and cfg.vocab != vocab_tok:
                v.errors.append(f"{f}: model vocab {cfg.vocab} != tokenizer vocab {vocab_tok}")
        except Exception as e:
            v.errors.append(f"{f} does not open as a weights-only checkpoint ({type(e).__name__}: {e})")


def safetensors_summary(path: Path) -> dict[str, Any]:
    """Tensor count and parameter count from a safetensors header (no tensor is loaded)."""
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n < 100 * 2**20:
            raise ValueError("invalid safetensors header length")
        header = json.loads(f.read(n))
    tensors = {k: t for k, t in header.items() if k != "__metadata__"}
    params = 0
    for t in tensors.values():
        size = 1
        for d in t["shape"]:
            size *= int(d)
        params += size
    return {"tensors": len(tensors), "parameters": params}


def qlora_adapter_dir(root: Path) -> Path | None:
    for cand in (root / "adapter", root):
        if (cand / "adapter_config.json").exists():
            return cand
    return None


def _validate_qlora(root: Path, v: _Validation) -> None:
    ad = qlora_adapter_dir(root)
    if ad is None:
        v.warnings.append("no adapter_config.json: metrics only, the adapter cannot be served")
    else:
        cfg = _read_json(ad / "adapter_config.json", v)
        if isinstance(cfg, dict):
            v.detected["base_model"] = cfg.get("base_model_name_or_path")
            v.detected["lora"] = {
                k: cfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "target_modules", "peft_type")
            }
            if not cfg.get("base_model_name_or_path"):
                v.errors.append("adapter_config.json has no base_model_name_or_path")
        st = ad / "adapter_model.safetensors"
        if st.exists():
            try:
                v.detected["adapter_weights"] = safetensors_summary(st)
            except Exception as e:
                v.errors.append(f"adapter_model.safetensors is unreadable ({type(e).__name__}: {e})")
        elif (ad / "adapter_model.bin").exists():
            v.detected["adapter_weights"] = {"format": "bin"}
        else:
            v.errors.append("adapter folder has no adapter_model.safetensors / .bin")
    comp = _read_json(root / "comparison.json", v)
    if isinstance(comp, dict):
        v.detected["comparison"] = {
            k: comp.get(k) for k in ("base_model", "accuracy_delta", "train_rows", "validation_rows")
        }
    for tag in ("baseline", "adapted"):
        m = _read_json(root / f"{tag}_metrics.json", v)
        if isinstance(m, dict):
            v.detected[f"{tag}_metrics"] = m


def _validate_tinker_toolkit(root: Path, v: _Validation) -> None:
    for f in sorted((root / "registry").glob("*.json")) + sorted((root / "ledger").glob("*.json")):
        _read_json(f, v)
    v.detected["notebooks"] = sorted(p.parent.name for p in root.glob("*/run_state.json"))


VALIDATORS = {
    "tinker_export": _validate_tinker_export,
    "scratch_nb01": _validate_scratch,
    "qlora_nb02": _validate_qlora,
    "tinker_toolkit": _validate_tinker_toolkit,
}


def validate_folder(root: Path, kind: str) -> _Validation:
    v = _Validation()
    try:
        VALIDATORS[kind](root, v)
    except Exception as e:  # a validator bug must not lose the import
        v.errors.append(f"validator crashed: {type(e).__name__}: {e}")
    return v


# ------------------------------------------------------------------------------------- importing
def _existing_with_hash(imports_dir: Path, digest: str) -> Path | None:
    for m in imports_dir.glob(f"*/{MANIFEST}"):
        try:
            if json.loads(m.read_text(encoding="utf-8"))["archive"]["sha256"] == digest:
                return m.parent
        except Exception:
            continue
    return None


def import_archive(
    archive: str | Path,
    imports_dir: str | Path,
    *,
    name: str | None = None,
    force: bool = False,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_files: int = DEFAULT_MAX_FILES,
) -> ImportOutcome:
    """Validate and extract ``archive`` into ``imports_dir/<slug>``. Raises ``ImportError_``."""
    archive = Path(archive).expanduser().resolve()
    imports_dir = Path(imports_dir).resolve()
    if not archive.is_file():
        raise ImportError_(f"archive not found: {archive}")
    if not zipfile.is_zipfile(archive):
        raise ImportError_(f"not a ZIP archive: {archive.name}")
    imports_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256_path(archive)
    if not force and (prev := _existing_with_hash(imports_dir, digest)) is not None:
        man = json.loads((prev / MANIFEST).read_text(encoding="utf-8"))
        return ImportOutcome(prev.name, prev, man["kind"], man, already_imported=True)

    with zipfile.ZipFile(archive) as zf:
        members: list[tuple[zipfile.ZipInfo, str]] = []
        for info in zf.infolist():
            rel = _member_name(info)
            if rel is not None:
                members.append((info, rel))
        if not members:
            raise ImportError_("the archive contains no file")
        if len(members) > max_files:
            raise ImportError_(f"too many files ({len(members)} > {max_files})")
        declared = sum(i.file_size for i, _ in members)
        if declared > max_total_bytes:
            raise ImportError_(f"uncompressed size {declared / 2**30:.1f} GiB exceeds the limit")
        for info, rel in members:
            if info.file_size > 50 * 2**20 and info.file_size > MAX_RATIO * max(info.compress_size, 1):
                raise ImportError_(f"suspicious compression ratio for {rel} (zip bomb?)")
        root_prefix = _common_root([rel for _, rel in members])
        rels = [rel[len(root_prefix) :] for _, rel in members]
        kind = detect_kind(rels)
        if kind is None:
            sample = ", ".join(sorted(rels)[:12])
            raise ImportError_(
                "unrecognised archive layout. Expected a Tinker export (run_state.json + "
                "cost_ledger_shared.json), an ORION_01 output (metrics.json / tokenizer.json / *.pt), "
                f"or an ORION_02 QLoRA output (adapter/, comparison.json). Found: {sample}"
            )

        slug = slugify(name or archive.stem)
        final = imports_dir / slug
        k = 2
        while final.exists():
            final = imports_dir / f"{slug}-{k}"
            k += 1
        tmp = imports_dir / f".tmp-{uuid.uuid4().hex[:10]}"
        tmp.mkdir()
        try:
            written = 0
            files: list[dict[str, Any]] = []
            for (info, _), rel in zip(members, rels, strict=True):
                dest = tmp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                size = 0
                with zf.open(info) as src, dest.open("wb") as out:
                    while block := src.read(1 << 20):
                        size += len(block)
                        written += len(block)
                        if size > info.file_size or written > max_total_bytes:
                            raise ImportError_(
                                f"{rel}: more data than declared (corrupt or malicious archive)"
                            )
                        h.update(block)
                        out.write(block)
                files.append({"path": rel, "size": size, "sha256": h.hexdigest()})
            v = validate_folder(tmp, kind)
            figures = sorted(f["path"] for f in files if Path(f["path"]).suffix.lower() in FIGURE_EXT)
            documents = sorted(f["path"] for f in files if Path(f["path"]).name in DOCUMENT_NAMES)
            manifest = {
                "format_version": MANIFEST_VERSION,
                "slug": final.name,
                "kind": kind,
                "imported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "archive": {
                    "name": archive.name,
                    "sha256": digest,
                    "size_bytes": archive.stat().st_size,
                    "root_prefix": root_prefix,
                },
                "files": files,
                "total_bytes": written,
                "validation": v.as_dict(),
                "detected": v.detected,
                "figures": figures,
                "documents": documents,
            }
            (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
            tmp.rename(final)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    return ImportOutcome(final.name, final, kind, manifest)


def list_imports(imports_dir: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    """(folder, manifest) of every completed import, oldest first. Unreadable manifests are skipped."""
    out: list[tuple[Path, dict[str, Any]]] = []
    d = Path(imports_dir)
    if not d.is_dir():
        return out
    for m in sorted(d.glob(f"*/{MANIFEST}")):
        if m.parent.name.startswith(".tmp-"):
            continue
        try:
            out.append((m.parent, json.loads(m.read_text(encoding="utf-8"))))
        except Exception:
            continue
    out.sort(key=lambda t: str(t[1].get("imported_at", "")))
    return out

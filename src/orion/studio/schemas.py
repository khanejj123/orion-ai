"""Registry data model. Plain dataclasses (JSON-serialisable), independent of the web layer."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Provenance = Literal["file", "computed", "user_reported"]
ModelStatus = Literal[
    "available", "pending", "missing_artifacts", "expired", "possibly_expired", "state_only"
]  # state_only: only a training-state checkpoint exists (resumable, but not sampleable)
RunStatus = Literal["completed", "in_progress", "pending", "unknown"]
Verification = Literal["confirmed", "mismatch", "unverified", "not_applicable"]

_HASH_CACHE: dict[tuple[str, int, float], str] = {}


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 of a file, cached on (path, size, mtime) so a rescan does not rehash large checkpoints."""
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(chunk):
                h.update(block)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


@dataclass(frozen=True)
class SourceRef:
    """A file the Studio read. ``sha256`` pins exactly which version of the file a value came from."""

    path: str
    sha256: str
    size_bytes: int
    modified: str

    @classmethod
    def of(cls, path: Path) -> SourceRef:
        st = path.stat()
        return cls(
            path=str(path),
            sha256=sha256_file(path),
            size_bytes=st.st_size,
            modified=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
        )


@dataclass
class Metric:
    name: str
    value: float | int | str | None
    provenance: Provenance
    source: SourceRef | None = None
    unit: str | None = None
    split: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    verification: Verification = "not_applicable"
    note: str = ""

    def __post_init__(self) -> None:
        if self.provenance == "file" and self.source is None:
            raise ValueError(f"metric {self.name!r}: provenance 'file' requires a source file")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            self.value = None
        if self.provenance == "user_reported" and self.verification == "not_applicable":
            self.verification = "unverified"


@dataclass
class Artifact:
    """A weight file, tokenizer, or remote checkpoint (``tinker://`` path)."""

    kind: (
        str  # weights | full_checkpoint | tokenizer | sampler_checkpoint | state_checkpoint | figure | other
    )
    location: str
    source: SourceRef | None = None
    saved: str | None = None
    ttl_days: float | None = None
    expires: str | None = None


@dataclass
class ModelRecord:
    id: str
    name: str
    family: str
    backend: str | None  # scratch_torch | tinker | None (not servable)
    status: ModelStatus
    description: str = ""
    base_model: str | None = None
    parent: str | None = None
    architecture: dict[str, Any] = field(default_factory=dict)
    artifacts: list[Artifact] = field(default_factory=list)
    metrics: list[Metric] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    serving: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def metric(self, name: str, provenance: Provenance | None = None) -> Metric | None:
        for m in self.metrics:
            if m.name == name and (provenance is None or m.provenance == provenance):
                return m
        return None


@dataclass
class Series:
    name: str
    steps: list[float]
    values: list[float]


@dataclass
class RunRecord:
    id: str
    model_id: str | None
    kind: str  # pretrain | sft | grpo | pilot | distill | eval | ablation | other
    status: RunStatus
    title: str = ""
    series: list[Series] = field(default_factory=list)
    summary: list[Metric] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    sources: list[SourceRef] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class EvalRecord:
    """One benchmark result computed from a per-item results file (``eval/*.jsonl``)."""

    id: str
    model_id: str | None
    benchmark: str
    n: int
    correct: int
    accuracy: float | None
    ci95: tuple[float, float] | None
    extra: dict[str, Any]
    source: SourceRef


@dataclass
class CostRecord:
    stage: str
    committed_usd: float
    budget_usd: float | None
    calls: int
    failed_calls: int
    tokens: dict[str, dict[str, int]]
    source: SourceRef
    note: str = "local conservative estimate written by the notebooks' CostLedger, not a provider invoice"


@dataclass
class ExperimentRecord:
    id: str
    title: str
    status: str  # planned | running | completed
    spec_path: str
    arms: list[dict[str, Any]]
    plan: dict[str, Any]
    notes: list[str] = field(default_factory=list)


@dataclass
class DatasetRecord:
    """A dataset or split described by a result file (sizes, hashes, decontamination) or a config."""

    id: str
    name: str
    role: str  # pretrain | sft | rl | eval | mixed | unknown
    provenance: Provenance
    source: SourceRef | None = None
    size: int | None = None
    unit: str = "items"
    detail: dict[str, Any] = field(default_factory=dict)
    used_by: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class ImportRecord:
    """One archive imported with ``orion-studio import`` (see ``orion.studio.importer``)."""

    slug: str
    kind: str
    path: str
    imported_at: str
    archive: dict[str, Any]
    files: int
    total_bytes: int
    validation: dict[str, Any]
    detected: dict[str, Any] = field(default_factory=dict)
    figures: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)


@dataclass
class IngestIssue:
    source: str
    level: Literal["info", "warning", "error"]
    message: str


@dataclass
class RegistrySnapshot:
    built_at: str
    studio_version: str
    models: list[ModelRecord] = field(default_factory=list)
    runs: list[RunRecord] = field(default_factory=list)
    evals: list[EvalRecord] = field(default_factory=list)
    costs: list[CostRecord] = field(default_factory=list)
    experiments: list[ExperimentRecord] = field(default_factory=list)
    datasets: list[DatasetRecord] = field(default_factory=list)
    imports: list[ImportRecord] = field(default_factory=list)
    issues: list[IngestIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def model(self, model_id: str) -> ModelRecord | None:
        return next((m for m in self.models if m.id == model_id), None)

    def run(self, run_id: str) -> RunRecord | None:
        return next((r for r in self.runs if r.id == run_id), None)

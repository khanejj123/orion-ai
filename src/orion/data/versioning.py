"""Content-addressed dataset versions.

A version id is the hash of (pipeline config, source specs + pinned revisions, shard
hashes). Identical inputs and code produce the same id; any change produces a new one.
The manifest is stored next to the shards and can be re-verified at training time.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DatasetManifest:
    name: str
    pipeline_config: dict[str, Any]
    sources: list[dict[str, Any]]
    shards: dict[str, str] = field(default_factory=dict)  # file name -> sha256
    stage_counts: dict[str, Any] = field(default_factory=dict)
    statistics: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    version: str = ""

    def compute_version(self) -> str:
        payload = json.dumps(
            {"config": self.pipeline_config, "sources": self.sources, "shards": self.shards}, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def add_shards(self, directory: Path, pattern: str = "*.bin") -> None:
        for p in sorted(directory.glob(pattern)):
            self.shards[p.name] = _sha256_file(p)

    def save(self, directory: Path) -> Path:
        self.version = self.compute_version()
        path = directory / "manifest.json"
        path.write_text(json.dumps(asdict(self), indent=2, default=str))
        return path

    @classmethod
    def load(cls, directory: Path) -> DatasetManifest:
        return cls(**json.loads((directory / "manifest.json").read_text(encoding="utf-8")))


def verify_manifest(directory: str | Path) -> list[str]:
    """Return a list of problems (empty = shards match the recorded version)."""
    directory = Path(directory)
    m = DatasetManifest.load(directory)
    problems = []
    for name, digest in m.shards.items():
        p = directory / name
        if not p.exists():
            problems.append(f"missing shard {name}")
        elif _sha256_file(p) != digest:
            problems.append(f"hash mismatch for {name}")
    if m.compute_version() != m.version:
        problems.append("version id does not match manifest content")
    return problems

"""Registry of training / evaluation data sources with licence metadata and streaming access.

Licences change; ``license_checked`` records when and how each entry was verified. Entries
marked ``"from memory - verify"`` MUST be checked on the dataset card before any
redistribution of derived data or model weights. ``commercial_use=False`` sources must not be
used for a model that will be used commercially.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

Role = Literal["pretrain", "sft", "eval"]


@dataclass(frozen=True)
class SourceSpec:
    name: str
    hf_path: str
    hf_config: str | None
    split: str
    text_fields: tuple[str, ...]
    domain: Literal["web", "math", "code", "qa"]
    role: Role
    license: str
    commercial_use: bool | None
    license_checked: str
    notes: str = ""

    def render(self, row: dict[str, Any]) -> str:
        return "\n\n".join(str(row[f]) for f in self.text_fields if row.get(f))


SOURCES: dict[str, SourceSpec] = {
    "fineweb-edu": SourceSpec(
        "fineweb-edu",
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "train",
        ("text",),
        "web",
        "pretrain",
        "ODC-By 1.0 (+ Common Crawl terms of use)",
        True,
        "from memory - verify",
        "Educational-quality web text; use the sample-10BT/100BT configs to bound size.",
    ),
    "open-web-math": SourceSpec(
        "open-web-math",
        "open-web-math/open-web-math",
        None,
        "train",
        ("text",),
        "math",
        "pretrain",
        "ODC-By 1.0 (+ Common Crawl terms of use)",
        True,
        "from memory - verify",
        "Math web pages with LaTeX preserved; quality filters must be math-aware.",
    ),
    "numinamath-cot": SourceSpec(
        "numinamath-cot",
        "AI-MO/NuminaMath-CoT",
        None,
        "train",
        ("problem", "solution"),
        "math",
        "sft",
        "CC BY-NC 4.0",
        False,
        "verified 2026-12-12 on the dataset card README",
        "NON-COMMERCIAL. Contains competition problems: decontaminate against MATH-500.",
    ),
    "gsm8k-train": SourceSpec(
        "gsm8k-train",
        "openai/gsm8k",
        "main",
        "train",
        ("question", "answer"),
        "math",
        "sft",
        "MIT",
        True,
        "from memory - verify",
    ),
    "the-stack-smol": SourceSpec(
        "the-stack-smol",
        "bigcode/the-stack-smol",
        None,
        "train",
        ("content",),
        "code",
        "pretrain",
        "Per-file permissive licences; The Stack terms of use (opt-out honoured)",
        None,
        "from memory - verify",
        "Small permissively-licensed code sample; check the gating terms.",
    ),
    "mbpp-train": SourceSpec(
        "mbpp-train",
        "google-research-datasets/mbpp",
        "full",
        "train",
        ("text", "code"),
        "code",
        "sft",
        "CC BY 4.0",
        True,
        "from memory - verify",
        "Use only the train split; test split is a benchmark.",
    ),
    # --- evaluation (never trained on) ---
    "gsm8k-test": SourceSpec(
        "gsm8k-test",
        "openai/gsm8k",
        "main",
        "test",
        ("question",),
        "math",
        "eval",
        "MIT",
        True,
        "from memory - verify",
    ),
    "math-500": SourceSpec(
        "math-500",
        "HuggingFaceH4/MATH-500",
        None,
        "test",
        ("problem",),
        "math",
        "eval",
        "MIT",
        True,
        "from memory - verify",
    ),
    "humaneval": SourceSpec(
        "humaneval",
        "openai/openai_humaneval",
        None,
        "test",
        ("prompt",),
        "code",
        "eval",
        "MIT",
        True,
        "from memory - verify",
    ),
    "mbpp-test": SourceSpec(
        "mbpp-test",
        "google-research-datasets/mbpp",
        "full",
        "test",
        ("text",),
        "code",
        "eval",
        "CC BY 4.0",
        True,
        "from memory - verify",
    ),
    "arc-challenge": SourceSpec(
        "arc-challenge",
        "allenai/ai2_arc",
        "ARC-Challenge",
        "test",
        ("question",),
        "qa",
        "eval",
        "CC BY-SA 4.0",
        True,
        "from memory - verify",
    ),
}


def stream_source(
    spec: SourceSpec, limit: int | None = None, revision: str | None = None
) -> Iterator[dict[str, str]]:
    """Stream documents ``{"id", "source", "text"}`` without downloading the full dataset.

    Requires ``datasets`` and network access to the Hugging Face Hub. Pin ``revision``
    (a commit hash) for reproducible dataset versions.
    """
    from datasets import load_dataset  # type: ignore[attr-defined]

    ds = load_dataset(spec.hf_path, spec.hf_config, split=spec.split, streaming=True, revision=revision)
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            return
        text = spec.render(row)
        if text:
            yield {"id": f"{spec.name}/{i}", "source": spec.name, "text": text}

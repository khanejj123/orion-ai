"""Test doubles. SYNTHETIC: no value here comes from a real run."""

from __future__ import annotations

import re

SPECIALS = ["<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>", "<|constrain|>"]
_SPLIT = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")


class FakeHarmonyTokenizer:
    """Character-level tokenizer with GPT-OSS special tokens as single ids (>= 100000)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for part in _SPLIT.split(text):
            if part in SPECIALS:
                out.append(100_000 + SPECIALS.index(part))
            else:
                out += [ord(c) for c in part]
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(
            ("" if skip_special_tokens else SPECIALS[i - 100_000]) if i >= 100_000 else chr(i) for i in ids
        )

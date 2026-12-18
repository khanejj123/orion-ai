"""Final-answer extraction from model outputs (GSM8K ``####``, LaTeX ``\\boxed{}``, MCQ letters)."""

from __future__ import annotations

import re

_NUMBER = r"[-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?"


def extract_boxed(text: str) -> str | None:
    r"""Content of the LAST ``\boxed{...}`` / ``\fbox{...}`` with balanced braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def extract_marked(text: str, marker: str = "####") -> list[str]:
    """All answers following ``marker`` (to detect multiple-answer reward hacking)."""
    return [m.strip() for m in re.findall(re.escape(marker) + r"\s*([^\n]+)", text)]


def extract_gsm8k(text: str, strict: bool = True) -> str | None:
    """GSM8K protocol: the number after the last ``####``. With ``strict=False`` falls back to
    a boxed answer, then to the last number in the text (lenient, reported separately)."""
    marked = extract_marked(text)
    if marked:
        m = re.search(_NUMBER, marked[-1])
        return _clean_number(m.group()) if m else None
    if strict:
        return None
    boxed = extract_boxed(text)
    if boxed is not None:
        m = re.search(_NUMBER, boxed)
        if m:
            return _clean_number(m.group())
    nums = re.findall(_NUMBER, text)
    return _clean_number(nums[-1]) if nums else None


def _clean_number(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def extract_choice(text: str, choices: str = "ABCDE") -> str | None:
    """Multiple-choice letter: ``Answer: C`` / ``(C)`` / ``\\boxed{C}``; last occurrence wins."""
    boxed = extract_boxed(text)
    if boxed and boxed.strip("() ").upper() in choices:
        return boxed.strip("() ").upper()
    pats = [
        rf"[Aa]nswer\s*(?:is|:)?\s*\(?([{choices}])\)?\b",
        rf"\(([{choices}])\)",
        rf"^\s*([{choices}])[\.\)]?\s*$",
    ]
    for pat in pats:
        found = re.findall(pat, text, flags=re.MULTILINE)
        if found:
            return str(found[-1]).upper()
    return None

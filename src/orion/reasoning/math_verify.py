"""Symbolic answer verification with SymPy.

``is_equivalent(pred, gold)`` returns True when the two answers denote the same mathematical
object. Pipeline: LaTeX/text normalisation -> SymPy parsing -> exact comparison
(``simplify(a - b) == 0``, element-wise for tuples, equations compared by right-hand side).
Decimals are converted to exact rationals, so ``0.5 == 1/2`` but ``3.14 != pi`` (numeric
approximations of irrational answers are rejected by default, as in the MATH protocol).

SymPy can hang on adversarial inputs: comparisons run under a wall-clock timeout (SIGALRM in
the main thread; elsewhere only cheap checks are performed).
"""

from __future__ import annotations

import re
import signal
import threading
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, TypeVar

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

T = TypeVar("T")
_TRANSFORMS = (*standard_transformations, implicit_multiplication_application, convert_xor)


class VerificationTimeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: float):  # type: ignore[no-untyped-def]
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
        yield
        return

    def handler(signum: int, frame: Any) -> None:
        raise VerificationTimeout

    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _brace_group(s: str, k: int) -> tuple[str, int]:
    """Content of the ``{...}`` group starting at ``k`` (or the single char at ``k``)."""
    if k < len(s) and s[k] == "{":
        depth = 0
        for j in range(k, len(s)):
            depth += s[j] == "{"
            depth -= s[j] == "}"
            if depth == 0:
                return s[k + 1 : j], j + 1
    return (s[k], k + 1) if k < len(s) else ("", k)


def _replace_frac(s: str) -> str:
    # \frac{a}{b} -> ((a)/(b)) with balanced braces, repeatedly (handles nesting)
    while True:
        m = re.search(r"\\[dt]?frac", s)
        if not m:
            return s
        i = m.end()

        a, j = _brace_group(s, i)
        b, k = _brace_group(s, j)
        s = s[: m.start()] + f"(({a})/({b}))" + s[k:]


def normalize_answer(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|mathbf|textbf|operatorname)\{([^}]*)\}", r"\1", s)
    for tok in (
        "\\left",
        "\\right",
        "\\!",
        "\\,",
        "\;",
        "\\:",
        "\\displaystyle",
        "^\\circ",
        "^{\\circ}",
        "°",
    ):
        s = s.replace(tok, "")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,000 -> 1000
    s = _replace_frac(s)
    s = re.sub(r"\\sqrt\[(\w+)\]\{([^}]*)\}", r"((\2)**(1/(\1)))", s)
    s = re.sub(r"\\sqrt\{([^}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt(\w)", r"sqrt(\1)", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", "pi").replace("\\infty", "oo").replace("\\ln", "log").replace("\\log", "log")
    s = re.sub(r"\\(sin|cos|tan|exp)", r"\1", s)
    s = s.replace("{", "(").replace("}", ")").replace("\\", "")
    s = re.sub(r"\s+(?:units?|cm|m|km|kg|g|s|dollars?|degrees?)\s*$", "", s)
    return s.strip().rstrip(".")


def _to_sympy(s: str) -> Any:
    s = s.replace("^", "**")
    if "=" in s:  # "x = 3" -> 3 (compare values); keep relations with >1 '=' as-is
        parts = s.split("=")
        if len(parts) == 2:
            s = parts[1]
    expr = parse_expr(s, transformations=_TRANSFORMS, evaluate=True)
    return sympy.nsimplify(expr, rational=True) if expr.has(sympy.Float) else expr


def _split_tuple(s: str) -> list[str] | None:
    s = s.strip()
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        inner = s[1:-1]
        depth, parts, cur = 0, [], ""
        for ch in inner:
            depth += ch in "([{"
            depth -= ch in ")]}"
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        parts.append(cur)
        if len(parts) > 1:
            return [p.strip() for p in parts]
    if "," in s and not any(c in s for c in "()[]"):
        return [p.strip() for p in s.split(",")]
    return None


def _equal_exprs(a: Any, b: Any) -> bool:
    if a == b:
        return True
    try:
        diff = sympy.simplify(a - b)
        if diff == 0:
            return True
        # Robust numeric fallback for forms simplify cannot close (exact numbers only).
        if not diff.free_symbols:
            val = complex(sympy.N(diff, 30))
            return abs(val) < 1e-12
    except (TypeError, ValueError, AttributeError, sympy.SympifyError):
        return False
    return False


def is_equivalent(pred: str | None, gold: str | None, timeout_s: float = 3.0) -> bool:
    if pred is None or gold is None:
        return False
    p, g = normalize_answer(pred), normalize_answer(gold)
    if not p or not g:
        return False
    if p.replace(" ", "") == g.replace(" ", ""):
        return True
    pt, gt = _split_tuple(p), _split_tuple(g)
    if pt is not None or gt is not None:
        if pt is None or gt is None or len(pt) != len(gt):
            return False
        return all(is_equivalent(a, b, timeout_s) for a, b in zip(pt, gt, strict=True))
    try:
        with _time_limit(timeout_s):
            return bool(_equal_exprs(_to_sympy(p), _to_sympy(g)))
    except (VerificationTimeout, Exception):  # noqa: BLE001 - unparsable => not equivalent
        return False


def canonical_form(ans: str | None, timeout_s: float = 2.0) -> str | None:
    """A hashable canonical string used to cluster equivalent answers (self-consistency)."""
    if ans is None:
        return None
    s = normalize_answer(ans)
    try:
        with _time_limit(timeout_s):
            return str(sympy.simplify(_to_sympy(s)))
    except (VerificationTimeout, Exception):  # noqa: BLE001
        return s.replace(" ", "")


def safe_call(fn: Callable[[], T], default: T, timeout_s: float = 3.0) -> T:
    try:
        with _time_limit(timeout_s):
            return fn()
    except (VerificationTimeout, Exception):  # noqa: BLE001
        return default

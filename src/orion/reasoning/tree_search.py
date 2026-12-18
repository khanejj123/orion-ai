"""EXPERIMENTAL step-level beam search over reasoning steps (Tree-of-Thoughts-style BFS,
Yao et al. 2023; PRM-guided search, Lightman et al. 2023).

A *state* is the list of steps so far. ``expand(state, k)`` proposes up to k next steps
(e.g. sampled from the LM until a newline), ``value(state)`` scores partial solutions (a
process reward model, a verifier, or a heuristic) and ``is_terminal(state)`` detects final
answers. The search keeps the ``beam_width`` best states per depth and stops at the first
terminal state with ``value >= accept_threshold`` or when the expansion budget is spent.

Whether search beats sampling at equal compute depends on the quality of ``value``; with a
weak value function it can be worse than self-consistency. Measure before using it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

State = list[str]


@dataclass
class SearchResult:
    best: State | None
    best_value: float
    expansions: int
    explored: int
    trace: list[tuple[int, float]] = field(default_factory=list)  # (depth, best value at depth)


def beam_search(
    root: State,
    expand: Callable[[State, int], list[str]],
    value: Callable[[State], float],
    is_terminal: Callable[[State], bool],
    beam_width: int = 4,
    branch: int = 4,
    max_depth: int = 8,
    max_expansions: int = 64,
    accept_threshold: float = 1.0,
) -> SearchResult:
    beam: list[tuple[float, State]] = [(value(root), root)]
    best: tuple[float, State | None] = (-float("inf"), None)
    expansions = explored = 0
    trace = []
    for depth in range(max_depth):
        children: list[tuple[float, State]] = []
        for _, state in beam:
            if expansions >= max_expansions:
                break
            expansions += 1
            for step in expand(state, branch):
                child = [*state, step]
                v = value(child)
                explored += 1
                if is_terminal(child):
                    if v > best[0]:
                        best = (v, child)
                    if v >= accept_threshold:
                        trace.append((depth, v))
                        return SearchResult(child, v, expansions, explored, trace)
                else:
                    children.append((v, child))
        if not children:
            break
        children.sort(key=lambda t: -t[0])
        beam = children[:beam_width]
        trace.append((depth, beam[0][0]))
    return SearchResult(best[1], best[0], expansions, explored, trace)

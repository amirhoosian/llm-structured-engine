"""Deterministic evaluation subset selection with category diversity.

No randomness; no network. Same input + limit + strategy + seed -> same IDs.
`category_diverse`: round-robin across categories (sorted), tie-break by id;
within a category, cases sorted by id. `first`: first N by original order.
"""

from __future__ import annotations

from collections import defaultdict

try:  # package import (tests / `python -m evals.run_eval`)
    from .dataset import EvalCase
except ImportError:  # direct script execution (`python evals/run_eval.py`)
    from dataset import EvalCase  # type: ignore[no-redef]

__all__ = ["category_distribution", "select_subset"]

STRATEGIES = ("category_diverse", "first")


def category_distribution(cases: list[EvalCase]) -> dict[str, int]:
    dist: dict[str, int] = defaultdict(int)
    for c in cases:
        dist[c.category] += 1
    return dict(sorted(dist.items()))


def select_subset(cases: list[EvalCase], limit: int | None, *,
                  strategy: str = "category_diverse", seed: str = "llm-structured-engine") -> list[EvalCase]:
    """Deterministic subset of `limit` cases. `limit=None` -> all. Seed recorded; not random."""
    if limit is None:
        return list(cases)
    if limit <= 0:
        return []
    if strategy == "first":
        return list(cases[:limit])
    if strategy != "category_diverse":
        raise ValueError(f"unknown subset strategy {strategy!r}; choose one of {STRATEGIES}")

    # group by category; sort categories + ids deterministically; round-robin.
    by_cat: dict[str, list[EvalCase]] = defaultdict(list)
    for c in cases:
        by_cat[c.category].append(c)
    categories = sorted(by_cat)
    for cat in categories:
        by_cat[cat].sort(key=lambda c: c.id)

    selected: list[EvalCase] = []
    idx = {cat: 0 for cat in categories}
    while len(selected) < limit:
        progressed = False
        for cat in categories:
            if len(selected) >= limit:
                break
            pool = by_cat[cat]
            if idx[cat] < len(pool):
                selected.append(pool[idx[cat]])
                idx[cat] += 1
                progressed = True
        if not progressed:
            break
    # stable order by id for reproducibility
    selected.sort(key=lambda c: c.id)
    return selected

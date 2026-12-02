"""Choose the ranking algorithm and rank pair results."""

from __future__ import annotations

from models import PairResult
from ranking.max_heap import top_t
from ranking.merge_sort import merge_sort

RANKING_METHODS = ("merge", "heap")


def pair_sort_key(result: PairResult) -> tuple[float, int, int]:
    """Sort key: final score, then the lower pair index first on ties.

    Negating the ids makes (0, 1) rank above (0, 2) when scores are equal in
    a highest-first sort. With this tie-breaker the heap (not stable) and
    Merge Sort produce exactly the same order.

    Time:  O(1).
    """
    return (result.scores.combined, -result.a_id, -result.b_id)


def rank_pairs(results: list[PairResult], method: str = "merge",
               top: int | None = None) -> list[PairResult]:
    """Rank pair results from most to least suspicious.

    Args:
        results: All k pair results.
        method: "merge" (Merge Sort) or "heap" (max-heap).
        top: If given, return only that many results.

    Returns:
        Results ordered by final score, highest first.

    Raises:
        ValueError: On an unknown method or a negative top.

    Time:  merge: O(k log k) (a full sort, then cut to top).
           heap:  O(k + t log k), t = top (or k), which is O(k log k) when
                  everything is ranked.
    Space: O(k).
    """
    if method not in RANKING_METHODS:
        raise ValueError(f"ranking method must be one of {RANKING_METHODS}, got {method!r}")
    if top is not None and top < 0:
        raise ValueError("top must be >= 0")

    if method == "merge":
        ranked = merge_sort(results, pair_sort_key)
        return ranked if top is None else ranked[:top]
    return top_t(results, len(results) if top is None else top, pair_sort_key)

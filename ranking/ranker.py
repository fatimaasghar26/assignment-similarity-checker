"""Rank pair results with Merge Sort."""

from __future__ import annotations

from models import PairResult
from ranking.merge_sort import merge_sort


def pair_sort_key(result: PairResult) -> tuple[float, int, int]:
    """Sort key: final score, then the lower pair index first on ties.

    Negating the ids makes (0, 1) rank above (0, 2) when scores are equal in
    a highest-first sort, so the order never depends on how the pairs came in.

    Time:  O(1).
    """
    return (result.scores.combined, -result.a_id, -result.b_id)


def rank_pairs(results: list[PairResult], top: int | None = None) -> list[PairResult]:
    """Rank pair results from most to least suspicious with Merge Sort.

    Args:
        results: All k pair results.
        top: If given, return only that many results.

    Returns:
        Results ordered by final score, highest first.

    Raises:
        ValueError: On a negative top.

    Time:  O(k log k): T(k) = 2T(k/2) + O(k) by the master theorem, in the
           best, average and worst case.
    Space: O(k).
    """
    if top is not None and top < 0:
        raise ValueError("top must be >= 0")
    ranked = merge_sort(results, pair_sort_key)
    return ranked if top is None else ranked[:top]

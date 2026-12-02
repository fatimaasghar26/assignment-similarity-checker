"""Merge Sort, descending by a key (hand-written, not sorted()/list.sort())."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

T = TypeVar("T")


def merge(left: list[T], right: list[T], key: Callable[[T], Any]) -> list[T]:
    """Merge two lists already sorted in descending order of key.

    Takes from left on ties, which keeps the sort stable.

    Time:  O(len(left) + len(right)): each step moves one element.
    Space: O(len(left) + len(right)) for the merged list.
    """
    merged: list[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) >= key(right[j]):       # >= : ties keep left first
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    while i < len(left):                         # copy whatever remains
        merged.append(left[i])
        i += 1
    while j < len(right):
        merged.append(right[j])
        j += 1
    return merged


def merge_sort(items: list[T], key: Callable[[T], Any]) -> list[T]:
    """Return a new list sorted by key, highest first (stable).

    Divide: split the list in half. Conquer: sort each half recursively.
    Combine: merge the two sorted halves.

    Recurrence T(k) = 2T(k/2) + O(k), so T(k) = O(k log k) by the master
    theorem (case 2): log k levels of recursion, O(k) merge work per level.

    Args:
        items: Elements to sort (not modified).
        key: Gives each element's sort value (any comparable, e.g. a tuple).

    Returns:
        New sorted list.

    Time:  O(k log k) in the best, average and worst case.
    Space: O(k) for the merged lists, plus O(log k) recursion depth.
    """
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    return merge(merge_sort(items[:mid], key), merge_sort(items[mid:], key), key)

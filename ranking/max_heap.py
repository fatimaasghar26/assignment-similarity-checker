"""Array-based binary max-heap (hand-written, not heapq).

Node i has children 2i+1 and 2i+2, and its parent is (i-1)//2.
Heap property: key(data[parent]) >= key(data[child]) for every node, so the
largest item is always data[0].
"""

from __future__ import annotations

from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class MaxHeap(Generic[T]):
    """Max-heap ordered by key(item)."""

    def __init__(self, key: Callable[[T], Any]) -> None:
        """Create an empty heap.

        Time:  O(1).
        Space: O(1).
        """
        self._key = key
        self._data: list[T] = []

    def __len__(self) -> int:
        """Number of items in the heap. Time O(1)."""
        return len(self._data)

    def _larger(self, i: int, j: int) -> bool:
        """True if data[i] should be above data[j]. Time O(1)."""
        return self._key(self._data[i]) > self._key(self._data[j])

    def _swap(self, i: int, j: int) -> None:
        self._data[i], self._data[j] = self._data[j], self._data[i]

    def _sift_up(self, index: int) -> None:
        """Move data[index] up while it is larger than its parent.

        Time:  O(log k): at most the height of the tree.
        Space: O(1).
        """
        while index > 0:
            parent = (index - 1) // 2
            if not self._larger(index, parent):
                break
            self._swap(index, parent)
            index = parent

    def _sift_down(self, index: int) -> None:
        """Move data[index] down while a child is larger, swapping with the
        larger child.

        Time:  O(log k).
        Space: O(1).
        """
        size = len(self._data)
        while True:
            largest = index
            left, right = 2 * index + 1, 2 * index + 2
            if left < size and self._larger(left, largest):
                largest = left
            if right < size and self._larger(right, largest):
                largest = right
            if largest == index:
                return
            self._swap(index, largest)
            index = largest

    def heapify(self, items: list[T]) -> None:
        """Replace the contents with items and build the heap bottom-up.

        Calls _sift_down from the last internal node back to the root. A node
        at height h costs O(h), and about k / 2^(h+1) nodes have height h, so
        the total is sum(h * k / 2^(h+1)) = O(k), not O(k log k).

        Time:  O(k).
        Space: O(k) for the copy.
        """
        self._data = list(items)
        for index in range(len(self._data) // 2 - 1, -1, -1):
            self._sift_down(index)

    def push(self, item: T) -> None:
        """Append item and sift it up.

        Time:  O(log k).
        Space: O(1) amortised.
        """
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def peek(self) -> T:
        """Return the largest item without removing it.

        Raises:
            IndexError: If the heap is empty.

        Time:  O(1).
        """
        if not self._data:
            raise IndexError("peek from an empty heap")
        return self._data[0]

    def pop(self) -> T:
        """Remove and return the largest item: move the last item to the root,
        then sift it down.

        Raises:
            IndexError: If the heap is empty.

        Time:  O(log k).
        Space: O(1).
        """
        if not self._data:
            raise IndexError("pop from an empty heap")
        top = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return top


def top_t(items: list[T], t: int, key: Callable[[T], Any]) -> list[T]:
    """Return the t highest items, highest first: heapify, then pop t times.

    Args:
        items: Elements to rank (not modified).
        t: How many to return (capped at len(items)).
        key: Sort value of each element.

    Raises:
        ValueError: If t < 0.

    Time:  O(k + t log k). For t = k this is a full heap sort, O(k log k);
           for a small t (the teacher only wants the top 10) it is close to O(k),
           cheaper than sorting everything.
    Space: O(k).
    """
    if t < 0:
        raise ValueError("t must be >= 0")
    heap: MaxHeap[T] = MaxHeap(key)
    heap.heapify(items)
    count = t if t < len(heap) else len(heap)
    return [heap.pop() for _ in range(count)]


def heap_sort_desc(items: list[T], key: Callable[[T], Any]) -> list[T]:
    """Return all items sorted highest first (heapify, then pop k times).

    Not stable by itself; the ranker uses a key with a tie-breaker, so the
    order is still fully determined.

    Time:  O(k) + O(k log k) = O(k log k).
    Space: O(k).
    """
    return top_t(items, len(items), key)

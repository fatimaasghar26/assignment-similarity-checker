"""Union-Find (disjoint set union): groups of students who copied together.

Pair scores only say "A and B are similar". When several students share one
source, the teacher sees many separate pairs: A-B, B-C, A-C. Union-Find joins
every suspicious pair into one group, so the teacher sees "A, B and C copied
together" at once. This is the same as finding the connected components of a
graph whose vertices are the documents and whose edges are the suspicious
pairs.

Each group is stored as a tree; the root is the group's representative.
    find(x)     follow parent links to the root
    union(x, y) hang the root of one tree under the root of the other

Two standard improvements keep the trees almost flat:
    union by rank      the shorter tree goes under the taller one, so a tree
                       of height h has at least 2^h nodes: height <= log2(d)
    path compression   after find(x), every node on the path points straight
                       at the root, so the next find is O(1)
Together they give O(alpha(d)) amortised time per operation, where alpha is
the inverse Ackermann function: alpha(d) <= 4 for any d that fits in memory,
so in practice each operation is constant time.

Example:
    suspicious pairs (0, 1), (1, 2), (4, 5) with d = 6
    groups -> {0, 1, 2}, {4, 5}; document 3 is alone (not a group)
"""

from __future__ import annotations


class UnionFind:
    """Disjoint sets over the elements 0 .. d-1.

    Attributes:
        parent: parent[x] is x's parent; parent[x] == x for a root.
        rank: Upper bound on the height of the tree under each root.
        sets: Number of disjoint sets.
    """

    def __init__(self, d: int) -> None:
        """Start with every element in its own set.

        Raises:
            ValueError: If d < 0.

        Time:  O(d).
        Space: O(d).
        """
        if d < 0:
            raise ValueError(f"size must be >= 0, got {d}")
        self.parent = list(range(d))
        self.rank = [0] * d
        self.sets = d

    def find(self, x: int) -> int:
        """Root (representative) of x's set, with path compression.

        Two passes, no recursion (so a long chain cannot overflow the stack):
        first walk up to the root, then point every node on the path at it.

        Raises:
            IndexError: If x is not in 0 .. d-1.

        Time:  O(alpha(d)) amortised; O(log d) worst case for one call.
        Space: O(1).
        """
        if not 0 <= x < len(self.parent):
            raise IndexError(f"element {x} is not in 0..{len(self.parent) - 1}")
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:          # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, x: int, y: int) -> bool:
        """Merge the sets of x and y (union by rank).

        Returns:
            True if they were in different sets, False if already together.

        Time:  O(alpha(d)) amortised (two finds + O(1)).
        Space: O(1).
        """
        root_x, root_y = self.find(x), self.find(y)
        if root_x == root_y:
            return False
        if self.rank[root_x] < self.rank[root_y]:
            root_x, root_y = root_y, root_x
        self.parent[root_y] = root_x           # shorter tree under the taller
        if self.rank[root_x] == self.rank[root_y]:
            self.rank[root_x] += 1
        self.sets -= 1
        return True

    def connected(self, x: int, y: int) -> bool:
        """True if x and y are in the same set.

        Time:  O(alpha(d)) amortised.
        """
        return self.find(x) == self.find(y)

    def components(self) -> list[list[int]]:
        """Every set as a sorted list of its elements, in order of their smallest element.

        Time:  O(d * alpha(d)): one find per element; elements are visited in
               increasing order, so each list is already sorted.
        Space: O(d).
        """
        by_root: dict[int, list[int]] = {}
        order: list[list[int]] = []
        for x in range(len(self.parent)):
            root = self.find(x)
            members = by_root.get(root)
            if members is None:
                members = by_root[root] = []
                order.append(members)
            members.append(x)
        return order

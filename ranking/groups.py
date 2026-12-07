"""Copy groups: join suspicious pairs into groups of students with Union-Find."""

from __future__ import annotations

from algorithms.union_find import UnionFind
from models import CopyGroup, PairResult
from ranking.merge_sort import merge_sort


def find_copy_groups(d: int, results: list[PairResult]) -> list[CopyGroup]:
    """Groups of documents connected by suspicious pairs.

    Two documents are in the same group if a chain of suspicious pairs links
    them (A-B and B-C put A, B and C together even if A-C scored low).
    Documents with no suspicious pair are not part of any group.

    Args:
        d: Number of documents (ids 0 .. d-1).
        results: Scored pairs (any order).

    Returns:
        Groups of 2 or more documents, largest first; equal sizes by highest
        score, then by smallest member (so the order is always the same).

    Time:  O(k * alpha(d)) to union the k pairs, O(d * alpha(d)) to collect
           the groups, O(g log g) to sort the g groups: O(k * alpha(d)) in
           total, i.e. linear in the number of pairs.
    Space: O(d).
    """
    uf = UnionFind(d)
    suspicious = [r for r in results if r.suspicious]
    for r in suspicious:
        uf.union(r.a_id, r.b_id)

    links: dict[int, int] = {}
    best: dict[int, float] = {}
    for r in suspicious:
        root = uf.find(r.a_id)
        links[root] = links.get(root, 0) + 1
        best[root] = max(best.get(root, 0.0), r.scores.combined)

    groups = [CopyGroup(members=members, links=links[uf.find(members[0])],
                        max_score=best[uf.find(members[0])])
              for members in uf.components() if len(members) >= 2]
    return merge_sort(groups, key=lambda g: (g.size, g.max_score, -g.members[0]))

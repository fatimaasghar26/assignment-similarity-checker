"""Tests for algorithms/union_find.py."""

import random

import pytest

from algorithms.union_find import UnionFind


def test_starts_with_every_element_alone():
    uf = UnionFind(4)
    assert uf.sets == 4
    assert uf.components() == [[0], [1], [2], [3]]
    assert not uf.connected(0, 1)


def test_union_joins_sets_and_counts_them():
    uf = UnionFind(6)
    assert uf.union(0, 1) is True
    assert uf.union(1, 2) is True
    assert uf.union(0, 2) is False            # already together
    assert uf.union(4, 5) is True
    assert uf.sets == 3
    assert uf.connected(0, 2) and not uf.connected(2, 3)
    assert uf.components() == [[0, 1, 2], [3], [4, 5]]


def test_path_compression_points_nodes_at_the_root():
    uf = UnionFind(5)
    # Build a chain by hand (no union by rank) to make the path long.
    uf.parent = [0, 0, 1, 2, 3]
    root = uf.find(4)
    assert root == 0
    assert uf.parent == [0, 0, 0, 0, 0]       # every node on the path now points at 0


def test_union_by_rank_keeps_trees_short():
    # Height can never exceed log2(d) with union by rank.
    d = 1024
    uf = UnionFind(d)
    rng = random.Random(1)
    for _ in range(3000):
        uf.union(rng.randrange(d), rng.randrange(d))
    assert max(uf.rank) <= 10                  # log2(1024)


def test_empty_and_invalid():
    assert UnionFind(0).components() == []
    with pytest.raises(ValueError):
        UnionFind(-1)
    with pytest.raises(IndexError):
        UnionFind(3).find(3)


def test_matches_a_graph_search_on_random_graphs():
    # Union-Find components must equal the connected components found by a
    # plain depth-first search on the same graph.
    rng = random.Random(7)
    for _ in range(100):
        d = rng.randint(1, 30)
        edges = [(rng.randrange(d), rng.randrange(d)) for _ in range(rng.randint(0, 40))]
        uf = UnionFind(d)
        for a, b in edges:
            uf.union(a, b)

        adjacency = {v: [] for v in range(d)}
        for a, b in edges:
            adjacency[a].append(b)
            adjacency[b].append(a)
        seen, expected = set(), []
        for start in range(d):
            if start in seen:
                continue
            stack, part = [start], []
            seen.add(start)
            while stack:
                v = stack.pop()
                part.append(v)
                for w in adjacency[v]:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            expected.append(sorted(part))
        assert uf.components() == expected
        assert uf.sets == len(expected)

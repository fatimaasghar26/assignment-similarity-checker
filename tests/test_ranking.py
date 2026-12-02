"""Tests for ranking/: scoring, Merge Sort, max-heap and the ranker."""

import random

import pytest

from models import PairResult, PairScores
from ranking.max_heap import MaxHeap, heap_sort_desc, top_t
from ranking.merge_sort import merge, merge_sort
from ranking.ranker import pair_sort_key, rank_pairs
from ranking.scoring import combined_score, is_suspicious, normalize_weights, validate_weights

WEIGHTS = {"lcs": 0.4, "rabin_karp": 0.35, "jaccard": 0.25}


def identity(x):
    return x


def pair(a_id, b_id, score):
    return PairResult(a_id=a_id, b_id=b_id, scores=PairScores(jaccard=0.0, combined=score))


# ---- scoring -----------------------------------------------------------

def test_combined_score_formula():
    scores = PairScores(jaccard=0.2, lcs=0.8, rabin_karp=0.6)
    assert combined_score(scores, WEIGHTS) == pytest.approx(0.4 * 0.8 + 0.35 * 0.6 + 0.25 * 0.2)


def test_filtered_pair_uses_only_jaccard():
    assert combined_score(PairScores(jaccard=0.04), WEIGHTS) == pytest.approx(0.25 * 0.04)


def test_identical_scores_give_final_one():
    assert combined_score(PairScores(jaccard=1, lcs=1, rabin_karp=1), WEIGHTS) == pytest.approx(1)


@pytest.mark.parametrize("weights", [
    {"lcs": 0.5, "rabin_karp": 0.5, "jaccard": 0.5},       # sums to 1.5
    {"lcs": 1.2, "rabin_karp": -0.2, "jaccard": 0.0},      # negative
    {"lcs": 0.5, "rabin_karp": 0.5},                       # missing key
    {"lcs": 0.5, "rabin_karp": 0.25, "jaccard": 0.25, "x": 0},
])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        validate_weights(weights)


def test_normalize_weights():
    assert normalize_weights({"lcs": 2, "rabin_karp": 1, "jaccard": 1}) == \
        {"lcs": 0.5, "rabin_karp": 0.25, "jaccard": 0.25}
    with pytest.raises(ValueError):
        normalize_weights({"lcs": 0, "rabin_karp": 0, "jaccard": 0})


def test_is_suspicious_boundary():
    assert is_suspicious(0.5, 0.5) and not is_suspicious(0.4999, 0.5)


# ---- Merge Sort --------------------------------------------------------

def test_merge_two_sorted_lists():
    assert merge([9, 5, 1], [8, 5, 2], identity) == [9, 8, 5, 5, 2, 1]


@pytest.mark.parametrize("size", [0, 1, 2, 3, 10, 257])
def test_merge_sort_matches_builtin(size):
    rng = random.Random(size)
    data = [rng.randint(0, 50) for _ in range(size)]
    original = list(data)
    assert merge_sort(data, identity) == sorted(data, reverse=True)
    assert data == original                        # input not modified


def test_merge_sort_is_stable():
    items = [("a", 1), ("b", 2), ("c", 1), ("d", 2)]
    assert merge_sort(items, lambda p: p[1]) == [("b", 2), ("d", 2), ("a", 1), ("c", 1)]


# ---- max-heap ----------------------------------------------------------

def test_push_pop_order_and_peek():
    heap = MaxHeap(identity)
    for x in [5, 1, 9, 3, 9]:
        heap.push(x)
    assert heap.peek() == 9 and len(heap) == 5
    assert [heap.pop() for _ in range(5)] == [9, 9, 5, 3, 1]


def test_empty_heap_errors():
    heap = MaxHeap(identity)
    with pytest.raises(IndexError):
        heap.pop()
    with pytest.raises(IndexError):
        heap.peek()


def test_heapify_then_pop_gives_sorted_order():
    rng = random.Random(3)
    data = [rng.random() for _ in range(300)]
    heap = MaxHeap(identity)
    heap.heapify(data)
    assert [heap.pop() for _ in range(len(data))] == sorted(data, reverse=True)


def test_heap_property_after_heapify():
    rng = random.Random(4)
    heap = MaxHeap(identity)
    heap.heapify([rng.randint(0, 99) for _ in range(100)])
    data = heap._data
    for child in range(1, len(data)):
        assert data[(child - 1) // 2] >= data[child]


def test_top_t():
    data = [4, 8, 1, 9, 7, 3]
    assert top_t(data, 3, identity) == [9, 8, 7]
    assert top_t(data, 0, identity) == []
    assert top_t(data, 100, identity) == [9, 8, 7, 4, 3, 1]
    with pytest.raises(ValueError):
        top_t(data, -1, identity)


def test_heap_sort_equals_merge_sort_with_tuple_keys():
    rng = random.Random(5)
    items = [(rng.randint(0, 5), i) for i in range(200)]   # many equal first parts
    assert heap_sort_desc(items, identity) == merge_sort(items, identity)


# ---- ranker -------------------------------------------------------------

def test_merge_and_heap_rank_identically():
    rng = random.Random(6)
    results = [pair(i, j, round(rng.random(), 1)) for i in range(15) for j in range(i + 1, 15)]
    by_merge = [(r.a_id, r.b_id) for r in rank_pairs(results, "merge")]
    by_heap = [(r.a_id, r.b_id) for r in rank_pairs(results, "heap")]
    assert by_merge == by_heap
    scores = [r.scores.combined for r in rank_pairs(results, "merge")]
    assert scores == sorted(scores, reverse=True)


def test_ties_are_broken_by_pair_index():
    results = [pair(1, 2, 0.5), pair(0, 2, 0.5), pair(0, 1, 0.5), pair(0, 3, 0.9)]
    for method in ("merge", "heap"):
        ranked = [(r.a_id, r.b_id) for r in rank_pairs(results, method)]
        assert ranked == [(0, 3), (0, 1), (0, 2), (1, 2)]


def test_rank_top():
    results = [pair(0, i, i / 10) for i in range(1, 10)]
    for method in ("merge", "heap"):
        top = rank_pairs(results, method, top=3)
        assert [r.b_id for r in top] == [9, 8, 7]


def test_rank_invalid_arguments():
    with pytest.raises(ValueError):
        rank_pairs([], "quick")
    with pytest.raises(ValueError):
        rank_pairs([], "merge", top=-1)


def test_pair_sort_key():
    assert pair_sort_key(pair(2, 5, 0.7)) == (0.7, -2, -5)

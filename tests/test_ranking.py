"""Tests for ranking/: scoring, Merge Sort, the ranker and copy groups."""

import random

import pytest

from models import PairResult, PairScores
from ranking.groups import find_copy_groups
from ranking.merge_sort import merge, merge_sort
from ranking.ranker import pair_sort_key, rank_pairs
from ranking.scoring import combined_score, is_suspicious, normalize_weights, validate_weights

WEIGHTS = {"lcs": 0.6, "rabin_karp": 0.4}


def identity(x):
    return x


def pair(a_id, b_id, score, suspicious=False):
    return PairResult(a_id=a_id, b_id=b_id, scores=PairScores(rabin_karp=0.0, combined=score),
                      suspicious=suspicious)


# ---- scoring -----------------------------------------------------------

def test_combined_score_formula():
    scores = PairScores(rabin_karp=0.6, lcs=0.8)
    assert combined_score(scores, WEIGHTS) == pytest.approx(0.6 * 0.8 + 0.4 * 0.6)


def test_filtered_pair_uses_only_rabin_karp():
    assert combined_score(PairScores(rabin_karp=0.01), WEIGHTS) == pytest.approx(0.4 * 0.01)


def test_identical_scores_give_final_one():
    assert combined_score(PairScores(rabin_karp=1, lcs=1), WEIGHTS) == pytest.approx(1)


@pytest.mark.parametrize("weights", [
    {"lcs": 0.5, "rabin_karp": 0.7},                       # sums to 1.2
    {"lcs": 1.2, "rabin_karp": -0.2},                      # negative
    {"lcs": 1.0},                                          # missing key
    {"lcs": 0.5, "rabin_karp": 0.5, "jaccard": 0},         # unknown key
])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        validate_weights(weights)


def test_normalize_weights():
    assert normalize_weights({"lcs": 3, "rabin_karp": 2}) == {"lcs": 0.6, "rabin_karp": 0.4}
    with pytest.raises(ValueError):
        normalize_weights({"lcs": 0, "rabin_karp": 0})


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


# ---- ranker -------------------------------------------------------------

def test_rank_pairs_orders_by_score():
    rng = random.Random(6)
    results = [pair(i, j, round(rng.random(), 1)) for i in range(15) for j in range(i + 1, 15)]
    scores = [r.scores.combined for r in rank_pairs(results)]
    assert scores == sorted(scores, reverse=True)


def test_ties_are_broken_by_pair_index():
    results = [pair(1, 2, 0.5), pair(0, 2, 0.5), pair(0, 1, 0.5), pair(0, 3, 0.9)]
    ranked = [(r.a_id, r.b_id) for r in rank_pairs(results)]
    assert ranked == [(0, 3), (0, 1), (0, 2), (1, 2)]


def test_rank_top():
    results = [pair(0, i, i / 10) for i in range(1, 10)]
    assert [r.b_id for r in rank_pairs(results, top=3)] == [9, 8, 7]


def test_rank_invalid_top():
    with pytest.raises(ValueError):
        rank_pairs([], top=-1)


def test_pair_sort_key():
    assert pair_sort_key(pair(2, 5, 0.7)) == (0.7, -2, -5)


# ---- copy groups ----------------------------------------------------------

def test_groups_follow_chains_of_suspicious_pairs():
    # 0-1 and 1-2 are suspicious, 0-2 is not: still one group {0, 1, 2}.
    results = [pair(0, 1, 0.8, True), pair(1, 2, 0.5, True), pair(0, 2, 0.1),
               pair(4, 5, 0.9, True), pair(3, 4, 0.2)]
    groups = find_copy_groups(6, results)
    assert [g.members for g in groups] == [[0, 1, 2], [4, 5]]
    assert [g.links for g in groups] == [2, 1]
    assert [g.max_score for g in groups] == [0.8, 0.9]


def test_no_suspicious_pairs_means_no_groups():
    assert find_copy_groups(4, [pair(0, 1, 0.2), pair(2, 3, 0.1)]) == []


def test_groups_of_equal_size_sorted_by_best_score():
    results = [pair(0, 1, 0.4, True), pair(2, 3, 0.9, True), pair(4, 5, 0.9, True)]
    assert [g.members for g in find_copy_groups(6, results)] == [[2, 3], [4, 5], [0, 1]]

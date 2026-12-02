"""Tests for algorithms/lcs.py."""

import random
import sys
from functools import lru_cache

import pytest

from algorithms.lcs import (
    LCSTableTooLarge,
    alignment_to_spans,
    hirschberg_alignment,
    lcs_alignment,
    lcs_for_pair,
    lcs_length_optimized,
    lcs_similarity,
    lcs_table,
    lcs_with_backtrack,
)
from models import MatchSpan


def words(text):
    return text.split()


def reference_lcs(a, b):
    """Independent top-down recursive LCS (memoised), used as the answer key."""
    sys.setrecursionlimit(10_000)

    @lru_cache(maxsize=None)
    def solve(i, j):
        if i == len(a) or j == len(b):
            return 0
        if a[i] == b[j]:
            return 1 + solve(i + 1, j + 1)
        return max(solve(i + 1, j), solve(i, j + 1))

    return solve(0, 0)


def assert_valid_alignment(a, b, a_idx, b_idx):
    """Matched words are equal and positions strictly increase in both docs."""
    assert len(a_idx) == len(b_idx)
    for t in range(len(a_idx)):
        assert a[a_idx[t]] == b[b_idx[t]]
        if t:
            assert a_idx[t] > a_idx[t - 1] and b_idx[t] > b_idx[t - 1]


# ---- known answers -----------------------------------------------------

def test_clrs_textbook_example():
    a, b = list("ABCBDAB"), list("BDCABA")          # LCS length 4, e.g. "BCBA"
    assert lcs_length_optimized(a, b) == 4
    result = lcs_with_backtrack(a, b)
    assert result.length == 4
    assert_valid_alignment(a, b, result.a_indices, result.b_indices)
    assert len(hirschberg_alignment(a, b)) == 4


def test_matched_indices_point_at_the_common_words():
    a = words("the student wrote merge sort code yesterday")
    b = words("merge then sort code")
    result = lcs_with_backtrack(a, b)
    assert [a[i] for i in result.a_indices] == ["merge", "sort", "code"]
    assert result.a_indices == [3, 4, 5]
    assert result.b_indices == [0, 2, 3]


def test_table_values():
    table = lcs_table(words("a b"), words("b a b"))
    assert table[2][3] == 2
    assert table[0] == [0, 0, 0, 0]


# ---- similarity score --------------------------------------------------

@pytest.mark.parametrize("a, b, expected", [
    ("a b c d", "a c d e", 6 / 8),           # LCS "a c d" = 3 -> 2*3 / (4+4)
    ("x y z", "x y z", 1.0),
    ("x y z", "p q", 0.0),
    ("", "", 0.0),
    ("", "a b", 0.0),
])
def test_similarity_formula(a, b, expected):
    a, b = words(a), words(b)
    assert lcs_similarity(a, b) == pytest.approx(expected)
    assert lcs_with_backtrack(a, b).similarity == pytest.approx(expected)


def test_inserted_words_do_not_hide_a_copy():
    original = words("binary search halves the search range at every step")
    padded = words("so binary search basically halves the whole search range "
                   "at each and every single step")
    assert lcs_length_optimized(original, padded) == len(original)


def test_length_is_symmetric():
    a, b = words("a b c d e f"), words("b d f a")
    assert lcs_length_optimized(a, b) == lcs_length_optimized(b, a)


# ---- all versions agree with the reference -----------------------------

def test_all_versions_agree_on_random_inputs():
    rng = random.Random(11)
    for _ in range(300):
        vocab = [f"w{v}" for v in range(rng.randint(1, 6))]
        a = [rng.choice(vocab) for _ in range(rng.randint(0, 25))]
        b = [rng.choice(vocab) for _ in range(rng.randint(0, 25))]
        expected = reference_lcs(tuple(a), tuple(b))

        assert lcs_length_optimized(a, b) == expected

        full = lcs_with_backtrack(a, b)
        assert full.length == expected
        assert_valid_alignment(a, b, full.a_indices, full.b_indices)

        pairs = hirschberg_alignment(a, b)
        assert len(pairs) == expected
        assert_valid_alignment(a, b, [i for i, _ in pairs], [j for _, j in pairs])


def test_works_on_integer_word_codes():
    assert lcs_length_optimized([5, 1, 9, 1], [1, 9, 7]) == 2


# ---- guards for long documents -----------------------------------------

def test_backtrack_refuses_tables_over_the_limit():
    a, b = words("a b c d"), words("a b c d")           # 5 * 5 = 25 cells
    with pytest.raises(LCSTableTooLarge):
        lcs_with_backtrack(a, b, max_cells=24)
    assert lcs_with_backtrack(a, b, max_cells=25).length == 4


def test_lcs_alignment_falls_back_to_hirschberg():
    a = words("p q r s t u v")
    b = words("q x s t y v")
    small = lcs_alignment(a, b, max_cells=10)
    large = lcs_alignment(a, b, max_cells=10_000)
    assert small.method == "hirschberg" and large.method == "table"
    assert small.length == large.length == 4               # q s t v
    assert_valid_alignment(a, b, small.a_indices, small.b_indices)


def test_lcs_for_pair_skips_filtered_pairs():
    a, b = words("a b c"), words("a b c")
    assert lcs_for_pair(a, b, passed_filter=False) is None


def test_lcs_for_pair_length_only_for_ranking():
    result = lcs_for_pair(words("a b c"), words("a x c"), passed_filter=True)
    assert (result.length, result.method) == (2, "two-row")
    assert result.a_indices == [] and result.b_indices == []


def test_lcs_for_pair_alignment_for_detail_view():
    a, b = words("a b c"), words("a x c")
    assert lcs_for_pair(a, b, True, need_alignment=True).method == "table"
    fallback = lcs_for_pair(a, b, True, need_alignment=True, max_cells=4)
    assert fallback.method == "hirschberg" and fallback.a_indices == [0, 2]


# ---- alignment_to_spans ------------------------------------------------

def test_alignment_to_spans_groups_runs():
    # Words 0-2 of A match 5-7 of B as a run; then a single word 6 -> 10.
    spans = alignment_to_spans([0, 1, 2, 6], [5, 6, 7, 10])
    assert spans == [MatchSpan(0, 3, 5, 8), MatchSpan(6, 7, 10, 11)]


def test_alignment_to_spans_min_run_drops_scattered_words():
    spans = alignment_to_spans([0, 1, 2, 6], [5, 6, 7, 10], min_run=2)
    assert spans == [MatchSpan(0, 3, 5, 8)]


def test_alignment_to_spans_breaks_when_only_one_side_is_consecutive():
    assert len(alignment_to_spans([0, 1], [0, 2])) == 2
    assert alignment_to_spans([], []) == []

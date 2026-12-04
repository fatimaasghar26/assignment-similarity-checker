"""Tests for algorithms/ngram.py: fingerprints, Jaccard and the fast filter."""

import random

import pytest

import config
from algorithms.hashing import encode_tokens, rolling_window_hashes
from algorithms.ngram import (
    build_fingerprint,
    build_fingerprints,
    containment_similarity,
    intersection_size,
    jaccard_filter,
    jaccard_similarity,
    ngram_filter,
    ngram_similarity,
)


def words(text):
    return text.split()


# ---- containment -----------------------------------------------------------

@pytest.mark.parametrize("a, b, expected", [
    ({1, 2, 3}, {2, 3, 4}, 2 / 3),
    ({1, 2}, {1, 2, 3, 4, 5, 6}, 1.0),          # small set fully inside a big one
    ({1, 2}, {3, 4}, 0.0),
    (set(), {1, 2}, 0.0),
    (set(), set(), 0.0),
])
def test_containment_known_values(a, b, expected):
    assert containment_similarity(a, b) == pytest.approx(expected)
    assert containment_similarity(b, a) == pytest.approx(expected)


def test_containment_min_size_guards_tiny_documents():
    assert containment_similarity({1, 2}, set(range(100))) == 1.0
    assert containment_similarity({1, 2}, set(range(100)), min_size=10) == pytest.approx(0.2)


def test_short_copy_from_long_source():
    """Jaccard calls this 'not similar'; containment calls it a full copy."""
    source = build_fingerprint(words("a b c d e f g h i j k l m n o p q r s t"), 3)
    answer = build_fingerprint(words("e f g h i j"), 3)
    assert jaccard_similarity(source, answer) < 0.25
    assert containment_similarity(source, answer) == 1.0


def test_ngram_filter_keeps_short_copies_jaccard_drops():
    source = build_fingerprint(words(" ".join(f"w{i}" for i in range(200))), 3)
    answer = build_fingerprint(words(" ".join(f"w{i}" for i in range(50, 60))), 3)
    assert jaccard_filter([source, answer], 0.05).candidates == []
    assert len(ngram_filter([source, answer], 0.05).candidates) == 1


def exact_jaccard(a, b, n):
    """Reference answer on the real n-grams (tuples of words), no hashing."""
    grams_a = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    grams_b = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    union = grams_a | grams_b
    return len(grams_a & grams_b) / len(union) if union else 0.0


# ---- build_fingerprint --------------------------------------------------

def test_default_n_is_three():
    assert config.NGRAM_SIZE == 3
    assert build_fingerprint(words("a b c d e")) == build_fingerprint(words("a b c d e"), 3)


def test_fingerprint_has_one_hash_per_distinct_ngram():
    # 3-grams: (a b c) (b c a) (c a b) (a b c) -> 3 distinct.
    assert len(build_fingerprint(words("a b c a b c"), 3)) == 3


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_fingerprint_equals_set_of_rolling_hashes(n):
    tokens = words("one two three four five six seven")
    assert build_fingerprint(tokens, n) == set(rolling_window_hashes(encode_tokens(tokens), n))


def test_fingerprint_uses_precomputed_codes():
    tokens = words("p q r s t")
    assert build_fingerprint(tokens, 2, codes=encode_tokens(tokens)) == build_fingerprint(tokens, 2)


def test_n_changes_the_fingerprint():
    tokens = words("a b c d e f")
    assert len(build_fingerprint(tokens, 1)) == 6
    assert len(build_fingerprint(tokens, 4)) == 3


def test_short_and_empty_documents():
    assert build_fingerprint([], 3) == set()
    short = build_fingerprint(words("hello world"), 3)
    assert len(short) == 1
    assert jaccard_similarity(short, build_fingerprint(words("hello world"), 3)) == 1.0
    assert jaccard_similarity(short, build_fingerprint(words("other text"), 3)) == 0.0


def test_invalid_n_raises():
    with pytest.raises(ValueError):
        build_fingerprint(words("a b"), 0)


def test_build_fingerprints_one_per_document():
    docs = [words("a b c d"), words("x y z"), []]
    assert build_fingerprints(docs, 2) == [build_fingerprint(d, 2) for d in docs]


# ---- jaccard_similarity -------------------------------------------------

@pytest.mark.parametrize("a, b, expected", [
    ({1, 2, 3}, {2, 3, 4}, 0.5),
    ({1, 2}, {1, 2}, 1.0),
    ({1, 2}, {3, 4}, 0.0),
    ({1, 2, 3, 4}, {1}, 0.25),
    (set(), {1, 2}, 0.0),
    (set(), set(), 0.0),
])
def test_jaccard_known_values(a, b, expected):
    assert jaccard_similarity(a, b) == pytest.approx(expected)
    assert jaccard_similarity(b, a) == pytest.approx(expected)   # symmetric


def test_intersection_size_either_order():
    small, large = {1, 5}, set(range(100))
    assert intersection_size(small, large) == intersection_size(large, small) == 2


def test_ngram_similarity_worked_example():
    # 3-grams: A {abc, bcd}, B {abc, bce} -> 1 / 3.
    assert ngram_similarity(words("a b c d"), words("a b c e"), 3) == pytest.approx(1 / 3)


def test_hashed_jaccard_equals_exact_jaccard_on_random_documents():
    rng = random.Random(7)
    for _ in range(300):
        vocab = [f"w{v}" for v in range(rng.randint(2, 10))]
        a = [rng.choice(vocab) for _ in range(rng.randint(3, 40))]
        b = [rng.choice(vocab) for _ in range(rng.randint(3, 40))]
        n = rng.randint(1, 3)
        assert ngram_similarity(a, b, n) == pytest.approx(exact_jaccard(a, b, n))


def test_copy_scores_higher_than_unrelated_text():
    original = words("merge sort divides the array into two halves sorts each half "
                     "recursively and merges the sorted halves in linear time")
    lightly_edited = original[:8] + ["then"] + original[8:]
    unrelated = words("rabin karp computes a rolling hash over every window "
                      "of the pattern to find matches quickly")
    assert ngram_similarity(original, lightly_edited) > 0.7
    assert ngram_similarity(original, unrelated) == 0.0


# ---- jaccard_filter -----------------------------------------------------

@pytest.fixture
def batch():
    """Docs 0 and 2 are near-copies, doc 1 is unrelated, doc 3 shares a little."""
    base = words("dynamic programming solves problems by combining answers "
                 "to overlapping subproblems stored in a table")
    return build_fingerprints([
        base,
        words("hashing maps keys to buckets so lookups take constant time on average"),
        base[:-1] + ["matrix"],
        words("we solve problems by combining answers to small parts quickly"),
    ])


def test_filter_covers_every_pair_once(batch):
    result = jaccard_filter(batch, 0.3)
    d = len(batch)
    assert result.total_pairs == d * (d - 1) // 2
    pairs = [(i, j) for i, j, _ in result.candidates + result.skipped]
    assert sorted(pairs) == [(i, j) for i in range(d) for j in range(i + 1, d)]


def test_filter_keeps_only_similar_pairs(batch):
    result = jaccard_filter(batch, 0.3)
    assert [(i, j) for i, j, _ in result.candidates] == [(0, 2)]
    for _, _, score in result.skipped:
        assert score < 0.3


def test_filter_scores_match_jaccard(batch):
    result = jaccard_filter(batch, 0.0)
    for i, j, score in result.candidates:
        assert score == jaccard_similarity(batch[i], batch[j])


def test_threshold_boundaries(batch):
    assert len(jaccard_filter(batch, 0.0).candidates) == 6    # keeps every pair
    assert jaccard_filter(batch, 1.0).candidates == []        # no identical docs
    identical = build_fingerprints([words("a b c d"), words("a b c d")])
    assert len(jaccard_filter(identical, 1.0).candidates) == 1


def test_pair_exactly_at_threshold_is_kept():
    fps = [{1, 2, 3}, {2, 3, 4}]                  # Jaccard = 0.5
    assert len(jaccard_filter(fps, 0.5).candidates) == 1


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_invalid_threshold_raises(threshold):
    with pytest.raises(ValueError):
        jaccard_filter([{1}, {2}], threshold)


def test_filter_on_zero_or_one_document():
    assert jaccard_filter([], 0.1).total_pairs == 0
    assert jaccard_filter([{1, 2}], 0.1).total_pairs == 0

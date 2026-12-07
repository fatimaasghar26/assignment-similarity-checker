"""Tests for algorithms/hashing.py, naive.py, rabin_karp.py and phrases.py.

The central property: on any input, Rabin-Karp returns exactly the same
matches (and therefore the same score) as the brute-force baseline.
"""

import random

import pytest

from algorithms.hashing import (
    encode_tokens,
    polynomial_hash,
    power_mod,
    rolling_window_hashes,
    string_hash,
)
from algorithms.naive import naive_common_phrases, naive_similarity
from algorithms.phrases import merge_matches
from algorithms.rabin_karp import find_shared_phrases, rabin_karp_similarity
from models import MatchSpan


def words(text):
    return text.split()


# ---- hashing -----------------------------------------------------------

def test_string_hash_is_deterministic_and_spreads_words():
    sample = ["data", "date", "atad", "algorithm", "a", "b", ""]
    assert [string_hash(w) for w in sample] == [string_hash(w) for w in sample]
    assert len({string_hash(w) for w in sample}) == len(sample)


@pytest.mark.parametrize("base, exp, mod", [(2, 10, 1000), (1_000_003, 0, 97),
                                            (7, 123, 2**61 - 1), (5, 3, 1)])
def test_power_mod_matches_builtin(base, exp, mod):
    assert power_mod(base, exp, mod) == pow(base, exp, mod)


@pytest.mark.parametrize("k", [1, 2, 3, 7])
def test_rolling_hash_equals_hash_from_scratch(k):
    codes = encode_tokens(words("one two three four five six seven eight nine"))
    rolled = rolling_window_hashes(codes, k)
    assert rolled == [polynomial_hash(codes, i, k) for i in range(len(codes) - k + 1)]


def test_rolling_hash_short_input_and_bad_k():
    assert rolling_window_hashes([1, 2], 3) == []
    with pytest.raises(ValueError):
        rolling_window_hashes([1, 2, 3], 0)


# ---- known answers -----------------------------------------------------

def test_known_match_positions():
    a = words("x y a b c z")
    b = words("a b c q")
    assert naive_common_phrases(a, b, 3) == [(2, 0)]
    assert find_shared_phrases(a, b, 3) == [(2, 0)]


def test_matches_are_ordered_by_b_then_a():
    a = words("p q p q")
    b = words("p q x p q")
    expected = [(0, 0), (2, 0), (0, 3), (2, 3)]
    assert naive_common_phrases(a, b, 2) == expected
    assert find_shared_phrases(a, b, 2) == expected


def test_score_known_example():
    # Windows of A (k=2): "a b" "b c" "c d" -> 3;  of B: "b c" "c x" -> 2.
    # Matched: A has 1 ("b c"), B has 1 ("b c").
    # containment = max(1/3, 1/2) = 0.5;  resemblance = (1 + 1) / 5 = 0.4.
    result = rabin_karp_similarity(words("a b c d"), words("b c x"), 2)
    assert result.matches == [(1, 0)]
    assert (result.matched_windows_a, result.matched_windows_b) == (1, 1)
    assert result.total_windows == 5
    assert result.score == pytest.approx(0.5)
    assert result.resemblance == pytest.approx(0.4)


def test_short_answer_copied_from_long_source_scores_one():
    """The real-data flaw: a short answer copied whole from a long source."""
    source = [f"w{i}" for i in range(60)]
    answer = source[20:30]
    result = rabin_karp_similarity(source, answer, 3)
    assert result.score == 1.0
    assert result.resemblance < 0.5


def test_min_windows_guard_for_tiny_documents():
    long_doc = words("the merge step takes linear time so merge sort is fast overall")
    tiny = words("merge step takes")
    assert rabin_karp_similarity(long_doc, tiny, 3).score == 1.0
    assert rabin_karp_similarity(long_doc, tiny, 3, min_windows=10).score == pytest.approx(0.1)


def test_identical_documents_score_one():
    doc = words("dynamic programming stores answers to overlapping subproblems")
    assert rabin_karp_similarity(doc, doc, 3).score == 1.0
    assert naive_similarity(doc, doc, 3).score == 1.0


def test_unrelated_documents_score_zero():
    result = rabin_karp_similarity(words("alpha beta gamma delta"),
                                   words("one two three four"), 2)
    assert result.matches == [] and result.score == 0.0


def test_repeated_windows_counted_once_in_score():
    # Every window matches every window, but each side has only 3 windows.
    result = rabin_karp_similarity(words("the the the the"), words("the the the the"), 2)
    assert len(result.matches) == 9
    assert result.score == 1.0


@pytest.mark.parametrize("a, b, k", [
    ([], [], 1),
    ([], words("a b c"), 2),
    (words("a b"), words("a b"), 3),       # both shorter than k
])
def test_no_windows_gives_zero(a, b, k):
    assert rabin_karp_similarity(a, b, k).score == 0.0
    assert naive_similarity(a, b, k).score == 0.0


@pytest.mark.parametrize("matcher", [naive_common_phrases, find_shared_phrases])
@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k_raises(matcher, k):
    with pytest.raises(ValueError):
        matcher(words("a b"), words("a b"), k)


# ---- naive == Rabin-Karp -----------------------------------------------

EQUIVALENCE_CASES = [
    ("copied passage inside different text",
     "intro words here merge sort divides the array into halves then more",
     "other start merge sort divides the array into halves different end", 3),
    ("reordered sentences",
     "a b c d e f g h", "e f g h a b c d", 2),
    ("words inserted into a copy",
     "the quick brown fox jumps over the lazy dog",
     "the quick brown red fox jumps over the very lazy dog", 2),
    ("single-word phrases", "x y z x", "z x x q", 1),
    ("long phrase", "a b c d e f", "a b c d e f", 6),
    ("highly repetitive", "w w w w w w", "w w w w", 2),
]


@pytest.mark.parametrize("label, a, b, k", EQUIVALENCE_CASES,
                         ids=[c[0] for c in EQUIVALENCE_CASES])
def test_same_matches_on_hand_written_cases(label, a, b, k):
    a, b = words(a), words(b)
    assert find_shared_phrases(a, b, k) == naive_common_phrases(a, b, k)


def test_same_matches_and_scores_on_random_documents():
    """500 random pairs; a small vocabulary forces many repeated phrases."""
    rng = random.Random(2024)
    for _ in range(500):
        vocab = [f"w{v}" for v in range(rng.randint(2, 6))]
        a = [rng.choice(vocab) for _ in range(rng.randint(0, 30))]
        b = [rng.choice(vocab) for _ in range(rng.randint(0, 30))]
        k = rng.randint(1, 5)
        naive = naive_similarity(a, b, k)
        fast = rabin_karp_similarity(a, b, k)
        assert fast.matches == naive.matches, (a, b, k)
        assert fast.score == naive.score


@pytest.mark.parametrize("mod", [1, 2, 7, 101])
def test_verification_removes_window_hash_collisions(mod):
    """A tiny modulus makes many different windows share a hash (mod=1 makes
    every window collide). Verification must still give the exact answer."""
    rng = random.Random(mod)
    vocab = [f"t{v}" for v in range(8)]
    for _ in range(100):
        a = [rng.choice(vocab) for _ in range(25)]
        b = [rng.choice(vocab) for _ in range(25)]
        k = rng.randint(1, 4)
        assert find_shared_phrases(a, b, k, mod=mod) == naive_common_phrases(a, b, k)


def test_verification_removes_word_hash_collisions():
    """Even if every word got the same code, words are compared as strings."""
    a = words("alpha beta gamma delta alpha beta")
    b = words("beta gamma zeta alpha beta")
    same_codes_a, same_codes_b = [0] * len(a), [0] * len(b)
    result = find_shared_phrases(a, b, 2, a_codes=same_codes_a, b_codes=same_codes_b)
    assert result == naive_common_phrases(a, b, 2)


# ---- merge_matches -----------------------------------------------------

def test_merge_matches_builds_one_passage():
    # Hits at (0,2), (1,3), (2,4) with k = 3 form one 5-word passage.
    spans = merge_matches([(0, 2), (1, 3), (2, 4)], 3)
    assert spans == [MatchSpan(a_start=0, a_end=5, b_start=2, b_end=7)]
    assert spans[0].length == 5


def test_merge_matches_on_real_copy():
    a = words("intro text merge sort divides the array then unrelated words "
              "and binary search halves the range end")
    b = words("merge sort divides the array blah blah binary search halves the range")
    spans = merge_matches(find_shared_phrases(a, b, 3), 3)
    passages = [" ".join(a[s.a_start:s.a_end]) for s in spans]
    assert passages == ["merge sort divides the array",
                        "binary search halves the range"]
    for s in spans:
        assert a[s.a_start:s.a_end] == b[s.b_start:s.b_end]


# ---- Rabin-Karp as the fast filter ------------------------------------------

def _windows(tokens, k):
    from algorithms.hashing import encode_tokens
    from algorithms.rabin_karp import document_windows
    w = document_windows(encode_tokens(tokens), k)
    return w, set(w)


@pytest.mark.parametrize("seed", range(200))
def test_precomputed_score_equals_verified_score(seed):
    """rabin_karp_score (hash lookups only) gives the verified Rabin-Karp score."""
    from algorithms.rabin_karp import rabin_karp_score
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(rng.randint(2, 8))]
    a = [rng.choice(vocab) for _ in range(rng.randint(0, 40))]
    b = [rng.choice(vocab) for _ in range(rng.randint(0, 40))]
    k = rng.randint(1, 5)
    min_windows = rng.randint(1, 10)
    wa, sa = _windows(a, k)
    wb, sb = _windows(b, k)
    assert rabin_karp_score(wa, sa, wb, sb, min_windows) == pytest.approx(
        rabin_karp_similarity(a, b, k, min_windows=min_windows).score)


def test_document_shorter_than_k_has_no_windows():
    from algorithms.rabin_karp import rabin_karp_score
    wa, sa = _windows(["one", "two"], 3)
    wb, sb = _windows(["one", "two", "three"], 3)
    assert wa == [] and rabin_karp_score(wa, sa, wb, sb) == 0.0


def test_filter_splits_pairs_by_threshold():
    from algorithms.rabin_karp import rabin_karp_filter
    texts = [["a", "b", "c", "d", "e"], ["a", "b", "c", "d", "e"], ["v", "w", "x", "y", "z"]]
    windows = [_windows(t, 3) for t in texts]
    result = rabin_karp_filter([w for w, _ in windows], [s for _, s in windows], threshold=0.5)
    assert [(i, j) for i, j, _ in result.candidates] == [(0, 1)]
    assert [(i, j) for i, j, _ in result.skipped] == [(0, 2), (1, 2)]
    assert result.total_pairs == 3
    with pytest.raises(ValueError):
        rabin_karp_filter([], [], threshold=1.5)

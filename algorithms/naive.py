"""Brute-force baseline for the runtime comparison.

Compares every k-word window of A with every k-word window of B, word by
word, with no hashing. It is the reference answer: rabin_karp.py must return
exactly the same matches (tests/test_phrase_matching.py checks this).

Notation: n = len(A), m = len(B), k = phrase length in words.
"""

from __future__ import annotations

from algorithms.phrases import check_window_size, summarize_matches, window_count
from models import PhraseMatchResult


def windows_equal(a: list[str], i: int, b: list[str], j: int, k: int) -> bool:
    """Check a[i : i+k] == b[j : j+k] word by word, stopping at the first mismatch.

    Time:  O(k) worst case (when the windows are equal or differ only at the end).
    Space: O(1).
    """
    for offset in range(k):
        if a[i + offset] != b[j + offset]:
            return False
    return True


def naive_common_phrases(a: list[str], b: list[str], k: int
                         ) -> list[tuple[int, int]]:
    """Find every (i, j) where the k-word phrase at a[i] equals the one at b[j].

    Two nested loops over all window starts, each followed by windows_equal.
    The outer loop runs over B so the hits come out in the same order as
    Rabin-Karp's (by j, then i).

    Args:
        a: Tokens of document A (length n).
        b: Tokens of document B (length m).
        k: Phrase length in words (k >= 1).

    Returns:
        Matching start positions (i, j), ordered by j, then i.

    Raises:
        ValueError: If k < 1.

    Time:  O(n * m * k). There are (n-k+1)(m-k+1) window pairs and each
           comparison costs up to k word comparisons. Early exit on the first
           mismatch makes unrelated text faster in practice, but matching
           text, which is what plagiarism detection looks for, hits the bound.
    Space: O(1) extra, excluding the output list.
    """
    check_window_size(k)
    windows_a = window_count(len(a), k)
    windows_b = window_count(len(b), k)
    matches: list[tuple[int, int]] = []
    for j in range(windows_b):
        for i in range(windows_a):
            if windows_equal(a, i, b, j, k):
                matches.append((i, j))
    return matches


def naive_jaccard(a: list[str], b: list[str], n: int) -> float:
    """Jaccard of the word n-grams, rebuilt from the text for this one pair.

    No hashing and no precomputation: each n-gram is a tuple of n words, so
    building and comparing the sets copies and compares whole n-grams. Uses
    the same short-document rule as ngram.build_fingerprint (a document with
    fewer than n words is one n-gram), so the score equals the hashed one.

    Time:  O((n_a + n_b) * n) per pair.
    Space: O((n_a + n_b) * n).
    """
    grams_a, grams_b = _grams(a, n), _grams(b, n)
    common = 0
    for gram in grams_a:
        if gram in grams_b:
            common += 1
    union = len(grams_a) + len(grams_b) - common
    return common / union if union else 0.0


def _grams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """The set of word n-grams as tuples (one n-gram if shorter than n)."""
    if 0 < len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def naive_containment(a: list[str], b: list[str], n: int, min_size: int = 1) -> float:
    """Containment of the word n-grams, rebuilt from the text for this pair:
    |A ∩ B| / max(min(|A|, |B|), min_size). Same value as
    ngram.containment_similarity on the hashed fingerprints.

    Time:  O((n_a + n_b) * n) per pair.
    Space: O((n_a + n_b) * n).
    """
    grams_a, grams_b = _grams(a, n), _grams(b, n)
    if not grams_a or not grams_b:
        return 0.0
    common = 0
    for gram in grams_a:
        if gram in grams_b:
            common += 1
    return min(1.0, common / max(min(len(grams_a), len(grams_b)), min_size))


def naive_similarity(a: list[str], b: list[str], k: int,
                     min_windows: int = 1) -> PhraseMatchResult:
    """Naive matches plus the score (see phrases.summarize_matches).

    Uses the same summarize_matches as Rabin-Karp, so the two scores are
    identical whenever the matches are identical.

    Time:  O(n * m * k).
    Space: O(n + m + z), z = number of matches.
    """
    matches = naive_common_phrases(a, b, k)
    return summarize_matches(matches, len(a), len(b), k, min_windows)

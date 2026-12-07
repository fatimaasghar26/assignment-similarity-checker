"""Rabin-Karp shared-phrase detection between two documents.

1. Hash every word to an int (hashing.encode_tokens).
2. Hash every k-word window of A with a rolling hash and store
   hash -> [positions] in a dict.
3. Roll over every k-word window of B and look its hash up in the dict.
4. On a hash hit, compare the actual words to rule out a collision.

Notation: n = len(A), m = len(B), k = phrase length in words,
z = number of verified matches.

Note: single-pattern Rabin-Karp needs O(1) extra space, but finding all
shared phrases needs the O(n) dict built in step 2.

Rabin-Karp is also the pipeline's fast filter. Every document's window
hashes (steps 1-2) are computed ONCE, so scoring a pair is only a pass of
O(1) set lookups (rabin_karp_score). Pairs scoring below the threshold skip
LCS, the O(m * n) dynamic programming step (rabin_karp_filter). Only the
pairs that pass are matched again with verification (find_shared_phrases),
which also gives the word positions for highlighting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config
from algorithms.hashing import encode_tokens, rolling_window_hashes
from algorithms.naive import windows_equal
from algorithms.phrases import check_window_size, summarize_matches, window_count
from models import PhraseMatchResult


def build_hash_table(window_hashes: list[int]) -> dict[int, list[int]]:
    """Map each window hash to the list of positions where it occurs.

    Args:
        window_hashes: Output of hashing.rolling_window_hashes for document A.

    Returns:
        hash -> start positions in increasing order.

    Time:  O(n) average (dict insertion is O(1) average).
    Space: O(n).
    """
    table: dict[int, list[int]] = {}
    for position, h in enumerate(window_hashes):
        bucket = table.get(h)
        if bucket is None:
            table[h] = [position]
        else:
            bucket.append(position)
    return table


def find_shared_phrases(a: list[str], b: list[str], k: int,
                        a_codes: list[int] | None = None,
                        b_codes: list[int] | None = None,
                        base: int = config.HASH_BASE,
                        mod: int = config.HASH_MOD) -> list[tuple[int, int]]:
    """Find every (i, j) where a[i : i+k] == b[j : j+k].

    Verification compares the original words, not the word codes, so even a
    collision in the word hash itself cannot produce a false match.

    Args:
        a: Tokens of document A (length n).
        b: Tokens of document B (length m).
        k: Phrase length in words (k >= 1).
        a_codes, b_codes: Pre-computed encode_tokens output (the pipeline
            computes these once per document); computed here if omitted.
        base, mod: Rolling-hash parameters. Tests pass a tiny mod to force
            collisions and show that verification removes them.

    Returns:
        Verified matching start positions (i, j), ordered by j, then i:
        exactly the list naive.naive_common_phrases returns.

    Raises:
        ValueError: If k < 1.

    Time:  O(n + m + c * k) in total, where c is the number of hash hits that
           get verified (true matches plus collisions):
             - encoding and rolling hashes: O(n + m)
             - building the dict: O(n) average
             - scanning B with O(1) lookups: O(m) average
           With M = 2^61 - 1, collisions are negligible, so c = z. For normal
           text z is small, which gives O(n + m) on average.
           Worst case O(n * m * k): highly repetitive text (e.g. the same word
           repeated) makes every window match every window, so z = n * m.
           No algorithm that reports every pair can beat that, since the
           output itself has n * m entries.
    Space: O(n) for the dict of A's window hashes, plus O(m) for B's window
           hashes and O(z) for the output.
    """
    check_window_size(k)
    if a_codes is None:
        a_codes = encode_tokens(a)
    if b_codes is None:
        b_codes = encode_tokens(b)

    table = build_hash_table(rolling_window_hashes(a_codes, k, base, mod))
    matches: list[tuple[int, int]] = []
    for j, h in enumerate(rolling_window_hashes(b_codes, k, base, mod)):
        candidates = table.get(h)
        if candidates is None:
            continue
        for i in candidates:                     # same hash: verify the words
            if windows_equal(a, i, b, j, k):
                matches.append((i, j))
    return matches


def rabin_karp_similarity(a: list[str], b: list[str], k: int,
                          a_codes: list[int] | None = None,
                          b_codes: list[int] | None = None,
                          min_windows: int = 1) -> PhraseMatchResult:
    """Rabin-Karp matches plus the score (containment of matched windows,
    see phrases.summarize_matches).

    Use phrases.merge_matches(result.matches, k) to get passages to highlight.

    Time:  O(n + m) average (see find_shared_phrases).
    Space: O(n + m + z).
    """
    matches = find_shared_phrases(a, b, k, a_codes, b_codes)
    return summarize_matches(matches, len(a), len(b), k, min_windows)


# ---- the fast filter: Rabin-Karp on precomputed window hashes --------------

def document_windows(codes: list[int], k: int, base: int = config.HASH_BASE,
                     mod: int = config.HASH_MOD) -> list[int]:
    """Rolling hashes of every k-word window of one document (steps 1-2, done once).

    Returns:
        windows[i] = hash of codes[i : i+k]; empty if the document has fewer
        than k words (it has no complete phrase to share).

    Time:  O(L), one O(1) rolling step per window.
    Space: O(L).
    """
    check_window_size(k)
    if window_count(len(codes), k) == 0:
        return []
    return rolling_window_hashes(codes, k, base, mod)


def count_found(windows: list[int], other: set[int]) -> int:
    """How many windows (by position) have a hash that occurs in the other document.

    Time:  O(len(windows)): one O(1) average set lookup per window.
    Space: O(1).
    """
    found = 0
    for h in windows:
        if h in other:
            found += 1
    return found


def rabin_karp_score(windows_a: list[int], set_a: set[int],
                     windows_b: list[int], set_b: set[int],
                     min_windows: int = 1) -> float:
    """Rabin-Karp score of a pair from the precomputed window hashes.

    score = max(matched windows of A / windows of A,
                matched windows of B / windows of B)
    the same containment score summarize_matches computes from verified
    matches. Hash hits are not verified here: with M = 2^61 - 1 a collision
    is so unlikely that the score is the same (tested against the verified
    version), and the pairs that matter are verified anyway before they are
    shown.

    Args:
        windows_a, windows_b: document_windows of A and B.
        set_a, set_b: set(windows_a), set(windows_b), built once per document.
        min_windows: Smallest denominator per side (short-document guard).

    Returns:
        Score in [0, 1]; 0.0 if either document has no window.

    Time:  O(n + m) average: one set lookup per window of each document.
    Space: O(1).
    """
    if not windows_a or not windows_b:
        return 0.0
    floor = max(1, min_windows)
    share_a = count_found(windows_a, set_b) / max(len(windows_a), floor)
    share_b = count_found(windows_b, set_a) / max(len(windows_b), floor)
    return min(1.0, max(share_a, share_b))


@dataclass
class FilterResult:
    """Outcome of screening all pairs with Rabin-Karp.

    Attributes:
        candidates: (i, j, score) for pairs with score >= threshold; these
            go on to verification and LCS.
        skipped: (i, j, score) for pairs below the threshold; they keep their
            Rabin-Karp score but skip LCS.
    Both lists are in pair order: (0,1), (0,2), ..., (d-2, d-1).
    """

    candidates: list[tuple[int, int, float]] = field(default_factory=list)
    skipped: list[tuple[int, int, float]] = field(default_factory=list)

    @property
    def total_pairs(self) -> int:
        """d(d-1)/2."""
        return len(self.candidates) + len(self.skipped)


def rabin_karp_filter(windows: list[list[int]], window_sets: list[set[int]],
                      threshold: float = config.FILTER_THRESHOLD,
                      min_windows: int = 1) -> FilterResult:
    """Score every pair with rabin_karp_score and split them by the threshold.

    Args:
        windows: document_windows of every document, computed once.
        window_sets: set(windows[i]) for every document, computed once.
        threshold: Pairs scoring below it skip LCS (0.0 keeps every pair).
        min_windows: Short-document guard (see rabin_karp_score).

    Returns:
        FilterResult with candidates and skipped pairs.

    Raises:
        ValueError: If threshold is outside [0, 1].

    Time:  O(d^2 * L): d(d-1)/2 pairs, each O(n + m) <= O(L). Running LCS on
           every pair instead would cost O(d^2 * L^2), so each skipped pair
           saves O(L^2) work.
    Space: O(d^2) for the result lists (the hashes are not copied).
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    result = FilterResult()
    d = len(windows)
    for i in range(d):
        for j in range(i + 1, d):
            score = rabin_karp_score(windows[i], window_sets[i], windows[j], window_sets[j],
                                     min_windows)
            if score >= threshold:
                result.candidates.append((i, j, score))
            else:
                result.skipped.append((i, j, score))
    return result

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
"""

from __future__ import annotations

import config
from algorithms.hashing import encode_tokens, rolling_window_hashes
from algorithms.naive import windows_equal
from algorithms.phrases import check_window_size, summarize_matches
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

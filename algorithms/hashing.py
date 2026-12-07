"""Polynomial hashing: word hashes and Rabin-Karp rolling window hashes.

Python's built-in hash() for strings is randomised per process, so it cannot
be used for reproducible results or benchmarks. These functions are
deterministic.

Window hash of codes c[0..k-1]:
    H = (c[0]*B^(k-1) + c[1]*B^(k-2) + ... + c[k-1]) mod M
Rolling to the next window removes c[0] and appends c[k] in O(1):
    H' = ((H - c[0]*B^(k-1)) * B + c[k]) mod M
"""

from __future__ import annotations

import config

WORD_BASE = 131  # base for hashing the characters of one word


def string_hash(word: str, base: int = WORD_BASE, mod: int = config.HASH_MOD) -> int:
    """Deterministic polynomial hash of one word (Horner's rule over characters).

    h = (ord(w[0])*base^(L-1) + ... + ord(w[L-1])) mod mod

    Args:
        word: A normalised token.
        base: Polynomial base.
        mod: Modulus.

    Returns:
        Integer in [0, mod).

    Time:  O(len(word)).
    Space: O(1).
    """
    h = 0
    for ch in word:
        h = (h * base + ord(ch)) % mod
    return h


def encode_tokens(tokens: list[str]) -> list[int]:
    """Map every token to its string_hash, so later stages compare integers.

    Args:
        tokens: Normalised words.

    Returns:
        codes, with codes[i] = string_hash(tokens[i]).

    Time:  O(total characters).
    Space: O(t), t = len(tokens).
    """
    return [string_hash(token) for token in tokens]


def power_mod(base: int, exponent: int, mod: int) -> int:
    """Compute base^exponent mod mod by repeated squaring.

    Used once per window size to get B^(k-1) for the rolling step.

    Time:  O(log exponent).
    Space: O(1).
    """
    if exponent < 0:
        raise ValueError("exponent must be non-negative")
    result = 1 % mod
    base %= mod
    while exponent > 0:
        if exponent & 1:
            result = (result * base) % mod
        base = (base * base) % mod
        exponent >>= 1
    return result


def polynomial_hash(codes: list[int], start: int, k: int,
                    base: int = config.HASH_BASE,
                    mod: int = config.HASH_MOD) -> int:
    """Hash of the window codes[start : start + k] computed from scratch.

    Time:  O(k).
    Space: O(1).
    """
    h = 0
    for idx in range(start, start + k):
        h = (h * base + codes[idx]) % mod
    return h


def roll_hash(current: int, outgoing: int, incoming: int, high_power: int,
              base: int = config.HASH_BASE, mod: int = config.HASH_MOD) -> int:
    """Slide a window one position to the right.

    Args:
        current: Hash of the current window.
        outgoing: Code leaving on the left.
        incoming: Code entering on the right.
        high_power: B^(k-1) mod M.
        base: Polynomial base B.
        mod: Modulus M.

    Returns:
        Hash of the next window. Python's % always returns a non-negative
        value, so the subtraction cannot produce a negative hash.

    Time:  O(1).
    Space: O(1).
    """
    return ((current - outgoing * high_power) * base + incoming) % mod


def rolling_window_hashes(codes: list[int], k: int,
                          base: int = config.HASH_BASE,
                          mod: int = config.HASH_MOD) -> list[int]:
    """Hashes of every length-k window: the first from scratch, the rest rolled.

    Args:
        codes: Token codes of one document.
        k: Window size in words (k >= 1).

    Returns:
        List of len(codes) - k + 1 hashes (empty if len(codes) < k);
        element i is the hash of codes[i : i + k].

    Raises:
        ValueError: If k < 1.

    Time:  O(t) instead of the O(t * k) of hashing each window separately.
    Space: O(t).
    """
    if k < 1:
        raise ValueError("window size k must be at least 1")
    count = len(codes) - k + 1
    if count <= 0:
        return []

    high_power = power_mod(base, k - 1, mod)
    hashes = [polynomial_hash(codes, 0, k, base, mod)]
    for i in range(1, count):
        hashes.append(roll_hash(hashes[-1], codes[i - 1], codes[i + k - 1],
                                high_power, base, mod))
    return hashes

"""Word n-gram fingerprints, Jaccard and containment: the fast filter.

Each document's fingerprint (the set of hashes of its word n-grams) is
built once. After that, comparing a pair is only a set intersection, with no
pass over the text, so all d(d-1)/2 pairs can be screened cheaply. Pairs
below the threshold skip the O(n * m) LCS step.

Two measures of the same intersection:
    Jaccard      |A ∩ B| / |A ∪ B|        how alike the two documents are
    containment  |A ∩ B| / min(|A|, |B|)  how much of the smaller one is copied
The pipeline uses containment (its score key is still called "jaccard"
for compatibility): it does not penalise a short answer copied from a long
source. Jaccard is kept for comparison and the tests.

Notation: L = tokens in one document, |A| and |B| = fingerprint sizes
(|A| <= L - n + 1), d = number of documents.

Example (n = 3):
    A = "a b c d" -> {h(a b c), h(b c d)}
    B = "a b c e" -> {h(a b c), h(b c e)}
    |A ∩ B| = 1, |A ∪ B| = 3, Jaccard = 1/3, containment = 1/2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import config
from algorithms.hashing import encode_tokens, polynomial_hash, rolling_window_hashes


def build_fingerprint(tokens: list[str], n: int = config.NGRAM_SIZE,
                      codes: list[int] | None = None) -> set[int]:
    """Set of hashes of all word n-grams of one document.

    Uses hashing.rolling_window_hashes, so each n-gram hash costs O(1) after
    the first one. Repeated n-grams collapse into one set element.

    Args:
        tokens: Preprocessed words of the document.
        n: Words per n-gram (default config.NGRAM_SIZE = 3).
        codes: Pre-computed encode_tokens(tokens), if available.

    Returns:
        Distinct n-gram hashes. A document with fewer than n words (but at
        least one) is treated as a single n-gram, so two identical short
        documents still match. An empty document gives an empty set.

    Raises:
        ValueError: If n < 1.

    Time:  O(L) (encoding the words + one rolling pass + set insertions,
           which are O(1) average each).
    Space: O(L).
    """
    if n < 1:
        raise ValueError(f"n-gram size must be at least 1, got {n}")
    if codes is None:
        codes = encode_tokens(tokens)
    if not codes:
        return set()
    if len(codes) < n:
        return {polynomial_hash(codes, 0, len(codes))}
    return set(rolling_window_hashes(codes, n))


def build_fingerprints(token_lists: list[list[str]],
                       n: int = config.NGRAM_SIZE) -> list[set[int]]:
    """Fingerprint every document once, before any pair is compared.

    Args:
        token_lists: Preprocessed tokens of each document.
        n: Words per n-gram.

    Returns:
        fingerprints[i] = build_fingerprint(token_lists[i], n).

    Time:  O(d * L), done once instead of once per pair (O(d^2 * L)).
    Space: O(d * L).
    """
    return [build_fingerprint(tokens, n) for tokens in token_lists]


def intersection_size(set_a: set[int], set_b: set[int]) -> int:
    """Count common elements by looping over the smaller set.

    Each membership test in the larger set is O(1) on average, so the cost
    depends only on the smaller set.

    Time:  O(min(|A|, |B|)) average.
    Space: O(1).
    """
    if len(set_a) > len(set_b):
        set_a, set_b = set_b, set_a
    count = 0
    for h in set_a:
        if h in set_b:
            count += 1
    return count


def jaccard_similarity(set_a: set[int], set_b: set[int]) -> float:
    """|A ∩ B| / |A ∪ B|, using |A ∪ B| = |A| + |B| - |A ∩ B|.

    The union is never built, so the only work is the intersection count.

    Args:
        set_a: Fingerprint of document A.
        set_b: Fingerprint of document B.

    Returns:
        Score in [0, 1]; 0.0 if both sets are empty.

    Time:  O(min(|A|, |B|)) average.
    Space: O(1).
    """
    common = intersection_size(set_a, set_b)
    union = len(set_a) + len(set_b) - common
    return common / union if union else 0.0


def containment_similarity(set_a: set[int], set_b: set[int], min_size: int = 1) -> float:
    """|A ∩ B| / min(|A|, |B|): the share of the SMALLER set found in the other.

    Also called the overlap coefficient. Jaccard divides by the union, so a
    short answer copied entirely from a long article scores low (on real
    student answers, verbatim copies averaged only 0.33). Containment asks the
    question a teacher asks, "how much of one document is in the other?", and
    gives that copy close to 1.

    min_size guards against tiny documents: a set smaller than min_size is
    divided by min_size instead, so a 3-word file whose phrases all occur
    somewhere else cannot score 1.0.

    Args:
        set_a: Fingerprint of document A.
        set_b: Fingerprint of document B.
        min_size: Smallest denominator (default 1 = plain containment).

    Returns:
        Score in [0, 1]; 0.0 if either set is empty.

    Time:  O(min(|A|, |B|)) average.
    Space: O(1).
    """
    if not set_a or not set_b:
        return 0.0
    common = intersection_size(set_a, set_b)
    return min(1.0, common / max(min(len(set_a), len(set_b)), min_size))


def ngram_similarity(tokens_a: list[str], tokens_b: list[str],
                     n: int = config.NGRAM_SIZE) -> float:
    """Jaccard similarity of two token lists (builds both fingerprints).

    Convenient for one-off comparisons and tests; the pipeline instead
    precomputes fingerprints with build_fingerprints.

    Time:  O(L_a + L_b).
    Space: O(L_a + L_b).
    """
    return jaccard_similarity(build_fingerprint(tokens_a, n),
                              build_fingerprint(tokens_b, n))


@dataclass
class FilterResult:
    """Outcome of screening all pairs with the Jaccard filter.

    Attributes:
        candidates: (i, j, jaccard) for pairs with jaccard >= threshold;
            these go on to Rabin-Karp and LCS.
        skipped: (i, j, jaccard) for pairs below the threshold; they keep
            their Jaccard score but skip the expensive steps.
    Both lists are in pair order: (0,1), (0,2), ..., (d-2, d-1).
    """

    candidates: list[tuple[int, int, float]] = field(default_factory=list)
    skipped: list[tuple[int, int, float]] = field(default_factory=list)

    @property
    def total_pairs(self) -> int:
        """d(d-1)/2."""
        return len(self.candidates) + len(self.skipped)


def jaccard_filter(fingerprints: list[set[int]],
                   threshold: float = config.FILTER_THRESHOLD,
                   similarity: Callable[[set[int], set[int]], float] = jaccard_similarity
                   ) -> FilterResult:
    """Score every pair with an n-gram set similarity and split them by the threshold.

    Args:
        fingerprints: Precomputed fingerprints, one per document.
        threshold: Pairs scoring below threshold are skipped (default
            config.FILTER_THRESHOLD). 0.0 keeps every pair; 1.0 keeps only
            pairs with identical fingerprints.
        similarity: The set measure (default Jaccard; the pipeline passes
            containment, see ngram_filter).

    Returns:
        FilterResult with candidates and skipped pairs.

    Raises:
        ValueError: If threshold is outside [0, 1].

    Time:  O(d^2 * L): d(d-1)/2 pairs, each an O(min(|A|, |B|)) <= O(L)
           intersection. Compare with O(d^2 * L^2) for running LCS on every
           pair: the filter saves O(L^2) work per skipped pair.
    Space: O(d^2) for the result lists (fingerprints are not copied).
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

    result = FilterResult()
    d = len(fingerprints)
    for i in range(d):
        for j in range(i + 1, d):
            score = similarity(fingerprints[i], fingerprints[j])
            if score >= threshold:
                result.candidates.append((i, j, score))
            else:
                result.skipped.append((i, j, score))
    return result


def ngram_filter(fingerprints: list[set[int]],
                 threshold: float = config.FILTER_THRESHOLD,
                 min_size: int = 1) -> FilterResult:
    """The pipeline's filter: jaccard_filter with containment as the measure.

    On real student answers the Jaccard filter dropped 13 of 57 copied
    answers (mostly short answers copied from a longer source); containment
    keeps them, because it measures the smaller document.

    Time:  O(d^2 * L), as jaccard_filter.
    Space: O(d^2).
    """
    return jaccard_filter(fingerprints, threshold,
                          lambda a, b: containment_similarity(a, b, min_size))

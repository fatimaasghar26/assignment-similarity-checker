"""Weighted combination of the three similarity scores.

final = w_lcs * LCS + w_rk * RabinKarp + w_j * Jaccard,  w_lcs + w_rk + w_j = 1.
Each score is in [0, 1], so the final score is too.
"""

from __future__ import annotations

import math

from models import PairScores

WEIGHT_KEYS = ("lcs", "rabin_karp", "jaccard")
_TOLERANCE = 1e-6


def validate_weights(weights: dict[str, float]) -> dict[str, float]:
    """Check the weights are exactly lcs, rabin_karp, jaccard, each >= 0, sum = 1.

    Args:
        weights: The three weights.

    Returns:
        A copy with float values.

    Raises:
        ValueError: On a missing or unknown key, a negative value, or a sum
            that differs from 1 by more than 1e-6. (normalize_weights can
            rescale user input first.)

    Time:  O(1) (three weights).
    Space: O(1).
    """
    if set(weights) != set(WEIGHT_KEYS):
        raise ValueError(f"weights must have exactly the keys {WEIGHT_KEYS}, "
                         f"got {sorted(weights)}")
    clean = {key: float(weights[key]) for key in WEIGHT_KEYS}
    for key, value in clean.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"weight '{key}' must be a finite number >= 0, got {value}")
    total = sum(clean.values())
    if abs(total - 1.0) > _TOLERANCE:
        raise ValueError(f"weights must sum to 1, got {total:.6f}")
    return clean


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Rescale non-negative weights so they sum to 1 (e.g. 2, 1, 1 -> 0.5, 0.25, 0.25).

    Raises:
        ValueError: On missing keys, negative values or an all-zero total.

    Time:  O(1).
    """
    if set(weights) != set(WEIGHT_KEYS):
        raise ValueError(f"weights must have exactly the keys {WEIGHT_KEYS}")
    values = {key: float(weights[key]) for key in WEIGHT_KEYS}
    # inf / nan would make every rescaled weight nan (inf / inf), so refuse them.
    if any(not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError("weights must be finite numbers >= 0")
    total = sum(values.values())
    if total <= 0:
        raise ValueError("at least one weight must be positive")
    return {key: value / total for key, value in values.items()}


def combined_score(scores: PairScores, weights: dict[str, float]) -> float:
    """final = w_lcs * LCS + w_rk * RabinKarp + w_j * Jaccard.

    For a pair skipped by the Jaccard filter, lcs and rabin_karp are None and
    count as 0, so its final score is w_j * Jaccard. Since its Jaccard is below
    the filter threshold, it ranks below pairs that showed real overlap.

    Args:
        scores: Individual scores in [0, 1].
        weights: Validated weights (see validate_weights).

    Returns:
        Final score in [0, 1].

    Time:  O(1).
    Space: O(1).
    """
    lcs = scores.lcs if scores.lcs is not None else 0.0
    rabin_karp = scores.rabin_karp if scores.rabin_karp is not None else 0.0
    return (weights["lcs"] * lcs
            + weights["rabin_karp"] * rabin_karp
            + weights["jaccard"] * scores.jaccard)


def is_suspicious(score: float, threshold: float) -> bool:
    """True if score >= threshold.

    Time:  O(1).
    """
    return score >= threshold

"""Word-level Longest Common Subsequence (dynamic programming).

The LCS is the longest list of words that appears in both documents in the
same order, not necessarily next to each other. So a copy with extra words
inserted, or a few words deleted, still has a long LCS with the original.

Recurrence, for prefixes a[0..i-1] and b[0..j-1]:
    L[i][j] = 0                              if i == 0 or j == 0
    L[i][j] = L[i-1][j-1] + 1                if a[i-1] == b[j-1]
    L[i][j] = max(L[i-1][j], L[i][j-1])      otherwise
Each cell needs only the cell above, to the left and diagonally above-left,
so the table is filled row by row in O(m * n) time.

Versions:
    lcs_length_optimized  two rows,          O(m*n) time, O(min(m, n)) space
    lcs_with_backtrack    full table,        O(m*n) time, O(m*n) space
    hirschberg_alignment  divide & conquer,  O(m*n) time, O(m + n) space

Guards for long documents (see lcs_for_pair):
    1. Time: LCS runs only on pairs whose Rabin-Karp score passed the filter.
    2. Memory: the full table is built only if (m+1)*(n+1) <= max_cells;
       larger pairs use Hirschberg, which gives an alignment of the same
       length in linear space.

Notation: m = len(a), n = len(b). The functions accept any lists whose
elements support == (words or integer word codes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Sequence

import config
from models import MatchSpan


class LCSTableTooLarge(ValueError):
    """Raised when the full DP table would exceed the configured cell limit."""


@dataclass
class LCSResult:
    """LCS of one pair.

    Attributes:
        length: Number of words in the LCS.
        similarity: length / min(m, n) (containment), in [0, 1].
        a_indices: Positions in A of the matched words, increasing.
        b_indices: Positions in B of the matched words; a[a_indices[t]] ==
            b[b_indices[t]] for every t. Both are empty when only the
            length was computed.
        method: "two-row", "table" or "hirschberg".
    """

    length: int
    similarity: float
    a_indices: list[int] = field(default_factory=list)
    b_indices: list[int] = field(default_factory=list)
    method: str = "two-row"


def lcs_similarity_from_length(length: int, m: int, n: int, min_words: int = 1) -> float:
    """LCS / min(m, n): the share of the shorter document that appears, in
    order, in the longer one (containment).

    1.0 for identical sequences and for a short text copied whole into (or
    from) a longer one; 0.0 if nothing is in common or a document is empty.
    The earlier formula 2 * LCS / (m + n) gave such a copy only about 0.5.

    min_words is the smallest denominator, so a document of a few words
    cannot score 1.0 just because those words occur in a long document.

    Time:  O(1).
    """
    if m == 0 or n == 0:
        return 0.0
    return min(1.0, length / max(min(m, n), min_words, 1))


# ---- (a) Two-row DP: length only -----------------------------------------

def _forward_row(a: Sequence[Hashable], a_lo: int, a_hi: int,
                 b: Sequence[Hashable], b_lo: int, b_hi: int) -> list[int]:
    """Last DP row for a[a_lo:a_hi] against every prefix of b[b_lo:b_hi].

    Returns row with row[t] = LCS(a[a_lo:a_hi], b[b_lo : b_lo + t]),
    t = 0 .. (b_hi - b_lo).

    Only two rows exist at any time: `prev` (row i-1) and `curr` (row i).
    After row i is finished, row i-1 is never needed again, so it is reused.

    Time:  O((a_hi - a_lo) * (b_hi - b_lo)).
    Space: O(b_hi - b_lo).
    """
    width = b_hi - b_lo
    prev = [0] * (width + 1)
    curr = [0] * (width + 1)
    for i in range(a_lo, a_hi):
        word = a[i]
        for t in range(1, width + 1):
            if word == b[b_lo + t - 1]:
                curr[t] = prev[t - 1] + 1
            else:
                up, left = prev[t], curr[t - 1]
                curr[t] = up if up >= left else left
        prev, curr = curr, prev          # swap: row i becomes "previous"
    return prev


def lcs_length_optimized(a: Sequence[Hashable], b: Sequence[Hashable]) -> int:
    """Length of the LCS using two rolling rows.

    The shorter document is used for the rows, so the row length is
    min(m, n) + 1.

    Args:
        a: Words (or word codes) of document A, length m.
        b: Words (or word codes) of document B, length n.

    Returns:
        Number of words in the longest common subsequence.

    Time:  O(m * n).
    Space: O(min(m, n)).
    """
    if len(b) > len(a):
        a, b = b, a                       # rows run over the shorter list
    return _forward_row(a, 0, len(a), b, 0, len(b))[-1]


def lcs_similarity(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Normalised LCS score 2 * LCS / (m + n), using the two-row version.

    Time:  O(m * n).
    Space: O(min(m, n)).
    """
    return lcs_similarity_from_length(lcs_length_optimized(a, b), len(a), len(b))


# ---- (b) Full table + backtracking: matched word positions ---------------

def lcs_table(a: Sequence[Hashable], b: Sequence[Hashable]) -> list[list[int]]:
    """Fill the full (m+1) x (n+1) DP table bottom-up.

    Returns:
        table, with table[i][j] = LCS length of a[:i] and b[:j].

    Time:  O(m * n).
    Space: O(m * n).
    """
    m, n = len(a), len(b)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        word = a[i - 1]
        row, above = table[i], table[i - 1]
        for j in range(1, n + 1):
            if word == b[j - 1]:
                row[j] = above[j - 1] + 1
            else:
                up, left = above[j], row[j - 1]
                row[j] = up if up >= left else left
    return table


def lcs_traceback(table: list[list[int]], a: Sequence[Hashable],
                  b: Sequence[Hashable]) -> list[tuple[int, int]]:
    """Walk back from table[m][n] to (0, 0) to recover the matched words.

    Why this needs the full table (and the two-row version cannot do it):
    the walk starts at the bottom-right cell and moves up, left or
    diagonally, choosing at each cell the neighbour its value came from.
    That walk visits rows m, m-1, ..., 1, so every row of the table must
    still exist. The two-row version overwrites row i-1 as soon as row i is
    done, so when the walk reaches an earlier row, its values are gone;
    recomputing each discarded row would cost O(m * n) again per row.
    Hirschberg's algorithm (below) is the way to get the alignment without
    storing the table.

    Rules at cell (i, j):
        a[i-1] == b[j-1]           -> this word is in the LCS, move diagonally
        table[i-1][j] >= table[i][j-1] -> move up (ties go up, deterministic)
        otherwise                  -> move left

    Returns:
        Matched index pairs (i, j) with a[i] == b[j], both increasing; the
        number of pairs equals table[m][n].

    Time:  O(m + n): every step decreases i or j.
    Space: O(LCS length) for the output.
    """
    i, j = len(a), len(b)
    pairs: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1]:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()                       # collected from the end
    return pairs


def _result_from_pairs(pairs: list[tuple[int, int]], m: int, n: int,
                       method: str) -> LCSResult:
    """Package aligned pairs as an LCSResult. Time O(LCS length)."""
    return LCSResult(length=len(pairs),
                     similarity=lcs_similarity_from_length(len(pairs), m, n),
                     a_indices=[i for i, _ in pairs],
                     b_indices=[j for _, j in pairs],
                     method=method)


def lcs_with_backtrack(a: Sequence[Hashable], b: Sequence[Hashable],
                       max_cells: int = config.LCS_MAX_TABLE_CELLS) -> LCSResult:
    """LCS length, score and the matched word positions in both documents.

    Args:
        a: Words of document A (length m).
        b: Words of document B (length n).
        max_cells: Refuse to build a table with more than this many cells.

    Returns:
        LCSResult with a_indices / b_indices for highlighting.

    Raises:
        LCSTableTooLarge: If (m+1) * (n+1) > max_cells. Use lcs_alignment
            to fall back to Hirschberg automatically.

    Time:  O(m * n) to fill the table + O(m + n) to backtrack.
    Space: O(m * n) for the table.
    """
    cells = (len(a) + 1) * (len(b) + 1)
    if cells > max_cells:
        raise LCSTableTooLarge(
            f"LCS table would need {cells:,} cells (limit {max_cells:,})")
    pairs = lcs_traceback(lcs_table(a, b), a, b)
    return _result_from_pairs(pairs, len(a), len(b), "table")


# ---- Hirschberg: matched positions in linear space ------------------------

def _backward_row(a: Sequence[Hashable], a_lo: int, a_hi: int,
                  b: Sequence[Hashable], b_lo: int, b_hi: int) -> list[int]:
    """Mirror of _forward_row working from the ends.

    Returns row with row[t] = LCS(a[a_lo:a_hi], b[b_lo + t : b_hi]),
    t = 0 .. (b_hi - b_lo).

    Time:  O((a_hi - a_lo) * (b_hi - b_lo)).
    Space: O(b_hi - b_lo).
    """
    width = b_hi - b_lo
    prev = [0] * (width + 1)
    curr = [0] * (width + 1)
    for i in range(a_hi - 1, a_lo - 1, -1):
        word = a[i]
        curr[width] = 0
        for t in range(width - 1, -1, -1):
            if word == b[b_lo + t]:
                curr[t] = prev[t + 1] + 1
            else:
                down, right = prev[t], curr[t + 1]
                curr[t] = down if down >= right else right
        prev, curr = curr, prev
    return prev


def _hirschberg(a: Sequence[Hashable], a_lo: int, a_hi: int,
                b: Sequence[Hashable], b_lo: int, b_hi: int,
                out: list[tuple[int, int]]) -> None:
    """Append the aligned pairs of a[a_lo:a_hi] vs b[b_lo:b_hi] to out, in order."""
    if a_lo >= a_hi or b_lo >= b_hi:
        return
    if a_hi - a_lo == 1:                  # one word left in A: find it in B
        word = a[a_lo]
        for j in range(b_lo, b_hi):
            if b[j] == word:
                out.append((a_lo, j))
                return
        return

    # Split A in half. The LCS passes from the top half to the bottom half at
    # some column k of B; pick the k that maximises forward[k] + backward[k].
    mid = (a_lo + a_hi) // 2
    forward = _forward_row(a, a_lo, mid, b, b_lo, b_hi)
    backward = _backward_row(a, mid, a_hi, b, b_lo, b_hi)
    best_k, best = 0, -1
    for k in range(b_hi - b_lo + 1):
        total = forward[k] + backward[k]
        if total > best:
            best_k, best = k, total

    _hirschberg(a, a_lo, mid, b, b_lo, b_lo + best_k, out)
    _hirschberg(a, mid, a_hi, b, b_lo + best_k, b_hi, out)


def hirschberg_alignment(a: Sequence[Hashable], b: Sequence[Hashable]
                         ) -> list[tuple[int, int]]:
    """Matched index pairs of an LCS without storing the table.

    Divide and conquer: split A in half, compute the forward DP row of the
    top half and the backward row of the bottom half (linear space each),
    find the best column of B to split at, then recurse on both halves.
    The alignment may differ from lcs_traceback's when several LCSs exist,
    but it always has the same length.

    Time:  O(m * n). The work halves at each recursion level:
           m*n + m*n/2 + m*n/4 + ... <= 2 * m * n.
    Space: O(m + n): two rows of length n + 1, recursion depth O(log m),
           and the output.
    """
    out: list[tuple[int, int]] = []
    _hirschberg(a, 0, len(a), b, 0, len(b), out)
    return out


# ---- Guards and highlighting helpers --------------------------------------

def lcs_alignment(a: Sequence[Hashable], b: Sequence[Hashable],
                  max_cells: int = config.LCS_MAX_TABLE_CELLS) -> LCSResult:
    """Matched positions, choosing the method by table size.

    Uses the full table + backtracking if (m+1)*(n+1) <= max_cells (faster),
    otherwise Hirschberg (linear space). Never raises for size.

    Time:  O(m * n).
    Space: O(m * n) under the cell limit, otherwise O(m + n).
    """
    if (len(a) + 1) * (len(b) + 1) <= max_cells:
        return lcs_with_backtrack(a, b, max_cells)
    return _result_from_pairs(hirschberg_alignment(a, b), len(a), len(b), "hirschberg")


def lcs_for_pair(a: Sequence[Hashable], b: Sequence[Hashable], passed_filter: bool,
                 need_alignment: bool = False,
                 max_cells: int = config.LCS_MAX_TABLE_CELLS) -> LCSResult | None:
    """The pipeline's entry point: apply both guards, then run the right version.

    - Pair failed the Rabin-Karp filter -> None, no LCS work at all.
    - Ranking (need_alignment=False)     -> two-row length only.
    - Detail view (need_alignment=True)  -> lcs_alignment (table or Hirschberg).

    Time:  O(1) if filtered out, otherwise O(m * n).
    Space: O(min(m, n)) for ranking; see lcs_alignment for the detail view.
    """
    if not passed_filter:
        return None
    if need_alignment:
        return lcs_alignment(a, b, max_cells)
    length = lcs_length_optimized(a, b)
    return LCSResult(length=length,
                     similarity=lcs_similarity_from_length(length, len(a), len(b)))


def alignment_to_spans(a_indices: list[int], b_indices: list[int],
                       min_run: int = 1) -> list[MatchSpan]:
    """Group matched positions into runs that are consecutive in both documents.

    LCS matches can be single scattered words; for highlighting, runs where
    both positions advance by exactly 1 are joined into one passage, and
    runs shorter than min_run words are dropped.

    Time:  O(LCS length).
    Space: O(number of runs).
    """
    spans: list[MatchSpan] = []
    count = len(a_indices)
    start = 0
    for t in range(1, count + 1):
        run_ends = (t == count
                    or a_indices[t] != a_indices[t - 1] + 1
                    or b_indices[t] != b_indices[t - 1] + 1)
        if run_ends:
            if t - start >= min_run:
                spans.append(MatchSpan(a_start=a_indices[start], a_end=a_indices[t - 1] + 1,
                                       b_start=b_indices[start], b_end=b_indices[t - 1] + 1))
            start = t
    return spans

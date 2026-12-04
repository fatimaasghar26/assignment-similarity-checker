"""Helpers shared by the naive and Rabin-Karp phrase matchers.

Both matchers produce the same list of (i, j) hits; these functions turn hits
into the window score and into merged passages for highlighting. Keeping
them in one place guarantees both matchers are scored the same way.
"""

from __future__ import annotations

from models import MatchSpan, PhraseMatchResult


def check_window_size(k: int) -> None:
    """Raise ValueError if the phrase length k is not a positive integer.

    Time:  O(1).
    """
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"phrase length k must be a positive integer, got {k!r}")


def window_count(length: int, k: int) -> int:
    """Number of k-word windows in a document of the given length (0 if shorter).

    Time:  O(1).
    """
    return max(0, length - k + 1)


def summarize_matches(matches: list[tuple[int, int]], n: int, m: int,
                      k: int, min_windows: int = 1) -> PhraseMatchResult:
    """Count the distinct matched windows on each side and compute the score.

    score (containment) = max(matched windows of A / windows of A,
                              matched windows of B / windows of B)
    i.e. how much of the more-copied document is shared. A window that
    matches several windows on the other side is counted once, so the score
    stays in [0, 1]; identical documents, and a short answer copied whole
    from a long article, both score 1.0.

    resemblance = (matched windows of A + of B) / (all windows) is the older
    symmetric score; it penalises length differences, so on real student
    answers verbatim copies averaged only 0.40 with it.

    Args:
        matches: (i, j) hits, i in A (length n), j in B (length m).
        n: Number of tokens in A.
        m: Number of tokens in B.
        k: Phrase length.
        min_windows: Smallest denominator per side, so a tiny document
            cannot reach 1.0 from one or two shared phrases.

    Returns:
        PhraseMatchResult holding the hits and the counts.

    Time:  O(n + m + z), z = len(matches).
    Space: O(n + m) for the "already counted" marks.
    """
    windows_a = window_count(n, k)
    windows_b = window_count(m, k)
    seen_a = [False] * windows_a
    seen_b = [False] * windows_b
    matched_a = matched_b = 0
    for i, j in matches:
        if not seen_a[i]:
            seen_a[i] = True
            matched_a += 1
        if not seen_b[j]:
            seen_b[j] = True
            matched_b += 1

    total = windows_a + windows_b
    resemblance = (matched_a + matched_b) / total if total else 0.0
    if windows_a and windows_b:
        floor = max(1, min_windows)
        score = min(1.0, max(matched_a / max(windows_a, floor),
                             matched_b / max(windows_b, floor)))
    else:
        score = 0.0
    return PhraseMatchResult(matches=matches, matched_windows_a=matched_a,
                             matched_windows_b=matched_b, total_windows=total,
                             score=score, resemblance=resemblance)


def merge_matches(matches: list[tuple[int, int]], k: int) -> list[MatchSpan]:
    """Join overlapping k-word hits on the same diagonal into longer passages.

    Hits (i, j) and (i+1, j+1) describe one passage of k+1 words. Every hit
    lies on the diagonal d = j - i; a run of hits with consecutive i on one
    diagonal becomes one MatchSpan covering a[i_first : i_last + k].

    The matchers emit hits ordered by j, so on any one diagonal i is already
    increasing and a single pass with one open run per diagonal is enough.

    Args:
        matches: Hits ordered by j, then i (as both matchers return them).
        k: Phrase length used to find them.

    Returns:
        Maximal passages, ordered by b_start then a_start.

    Time:  O(z + s log s), z = len(matches), s = number of passages (s <= z).
    Space: O(z).
    """
    open_runs: dict[int, tuple[int, int]] = {}   # diagonal -> (first i, last i)
    spans: list[MatchSpan] = []

    def close(diagonal: int, first: int, last: int) -> None:
        spans.append(MatchSpan(a_start=first, a_end=last + k,
                               b_start=first + diagonal, b_end=last + diagonal + k))

    for i, j in matches:
        diagonal = j - i
        run = open_runs.get(diagonal)
        if run is not None and run[1] == i - 1:
            open_runs[diagonal] = (run[0], i)        # extend the run
        else:
            if run is not None:
                close(diagonal, *run)               # gap: finish the old run
            open_runs[diagonal] = (i, i)

    for diagonal, (first, last) in open_runs.items():
        close(diagonal, first, last)

    return sorted(spans, key=lambda s: (s.b_start, s.a_start))

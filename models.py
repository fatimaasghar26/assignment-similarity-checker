"""Data containers passed between the pipeline stages.

These hold data only; all algorithmic work lives in the packages.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config


@dataclass
class Document:
    """One uploaded submission after preprocessing.

    Attributes:
        doc_id: Position of the document in the batch (0 .. d-1).
        filename: Original file name, shown in the results table.
        raw_text: Text exactly as extracted from the file (used for highlighting).
        tokens: Normalised words after preprocessing.
        offsets: offsets[i] = (start, end) character span of tokens[i] in raw_text,
            so token-level matches can be mapped back to the original text.
        codes: codes[i] = integer hash of tokens[i] (comparing ints is cheaper
            than comparing strings, and rolling hashes need numbers).
        windows: windows[i] = rolling hash of the phrase tokens[i : i+w]
            (w = phrase length), computed once per document.
        window_set: set(windows), the Rabin-Karp lookup table for this
            document, so each pair only needs O(1) membership tests.
    """

    doc_id: int
    filename: str
    raw_text: str
    tokens: list[str] = field(default_factory=list)
    offsets: list[tuple[int, int]] = field(default_factory=list)
    codes: list[int] = field(default_factory=list)
    windows: list[int] = field(default_factory=list)
    window_set: set[int] = field(default_factory=set)

    @property
    def length(self) -> int:
        """Number of tokens after preprocessing."""
        return len(self.tokens)


@dataclass(frozen=True)
class MatchSpan:
    """A passage shared by documents A and B (token indices, end exclusive)."""

    a_start: int
    a_end: int
    b_start: int
    b_end: int

    @property
    def length(self) -> int:
        """Number of words in the shared passage."""
        return self.a_end - self.a_start


@dataclass
class PhraseMatchResult:
    """Output of the naive and Rabin-Karp phrase matchers.

    Attributes:
        matches: Every (i, j) such that tokens_a[i : i+k] == tokens_b[j : j+k],
            ordered by j, then by i.
        matched_windows_a: Distinct windows of A that occur somewhere in B.
        matched_windows_b: Distinct windows of B that occur somewhere in A.
        total_windows: (n - k + 1) + (m - k + 1), counting 0 for a document
            shorter than k.
        score: containment, the larger of "share of A's windows matched" and
            "share of B's windows matched", in [0, 1]. A short answer copied
            whole from a long source scores 1. 0.0 when there are no windows.
        resemblance: (matched_windows_a + matched_windows_b) / total_windows,
            the earlier symmetric score, kept for comparison.
    """

    matches: list[tuple[int, int]]
    matched_windows_a: int
    matched_windows_b: int
    total_windows: int
    score: float
    resemblance: float = 0.0


@dataclass
class PairScores:
    """Individual and combined similarity scores, each in [0, 1].

    Both are containment scores: how much of the shorter document is found
    in the other. Every pair gets a Rabin-Karp score; lcs is None when the
    pair's Rabin-Karp score was below the filter threshold, so LCS was skipped.
    """

    rabin_karp: float
    lcs: float | None = None
    combined: float = 0.0


@dataclass
class PairResult:
    """Result of comparing one pair of documents."""

    a_id: int
    b_id: int
    scores: PairScores
    filtered: bool = False      # True if LCS was skipped (Rabin-Karp below the filter threshold)
    suspicious: bool = False    # True if combined >= suspicious threshold
    matches: list[MatchSpan] = field(default_factory=list)


@dataclass
class AnalysisSettings:
    """User-adjustable settings for one analysis run."""

    phrase_length: int = config.PHRASE_LENGTH
    filter_threshold: float = config.FILTER_THRESHOLD
    suspicious_threshold: float = config.SUSPICIOUS_THRESHOLD
    weights: dict[str, float] = field(default_factory=lambda: dict(config.WEIGHTS))
    remove_stopwords: bool = config.REMOVE_STOPWORDS
    top: int | None = None      # return only the top results (None = all pairs)
    ignore_common_text: bool = config.IGNORE_COMMON_TEXT   # drop text most submissions share


@dataclass
class CopyGroup:
    """Students connected by suspicious pairs (one Union-Find component).

    Attributes:
        members: Document ids in the group, in increasing order (size >= 2).
        links: Number of suspicious pairs inside the group.
        max_score: Highest final score among those pairs.
    """

    members: list[int]
    links: int
    max_score: float

    @property
    def size(self) -> int:
        """Number of documents in the group."""
        return len(self.members)


@dataclass
class AnalysisResult:
    """Everything one run produces.

    Attributes:
        documents: The prepared documents, indexed by doc_id.
        pairs: Pair results ranked from most to least suspicious.
        settings: Settings used for the run.
        stats: Counts and per-stage timings in milliseconds.
        groups: Copy groups found with Union-Find, largest first.
        ignored_phrases: Hashes of the shared-text phrases removed from every
            document (template files + text most submissions share).
    """

    documents: list[Document]
    pairs: list[PairResult]
    settings: AnalysisSettings
    stats: dict[str, float] = field(default_factory=dict)
    groups: list[CopyGroup] = field(default_factory=list)
    ignored_phrases: set[int] = field(default_factory=set)

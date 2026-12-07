"""Orchestrates the full analysis: documents in, ranked pairs and copy groups out.

Notation
    d  number of documents        k = d(d-1)/2 number of pairs
    L  words per document (avg)   w = phrase length (Rabin-Karp window)
    p  pairs that pass the Rabin-Karp filter

Steps and cost (run_optimized)
    1. Per document, once: tokens, word codes, window hashes    O(d * L)
    2. Every pair: Rabin-Karp score from the window hashes      k * O(L)
    3. Pairs with RK >= threshold: verified Rabin-Karp + LCS    p * O(L + L^2)
    4. Final score = w_lcs*LCS + w_rk*RK                        k * O(1)
    5. Rank with Merge Sort                                     O(k log k)
    6. Copy groups with Union-Find                              O(k * alpha(d))

Total complexity
    Without the filter every pair pays the full per-pair cost:
        (d(d-1)/2) * [ O(L) Rabin-Karp + O(L^2) LCS ] = O(d^2 * L^2)
    With the filter only p pairs pay for LCS:
        O(d*L) + k*O(L) + p*O(L^2) + O(k log k) + O(k * alpha(d))
        = O(d^2 * L  +  p * L^2  +  d^2 log d)
    The LCS term is what dominates, and the filter shrinks it from k*L^2 to
    p*L^2. If a fraction f = p/k of pairs pass, LCS work drops by a factor of
    1/f. In the worst case (every pair similar, p = k) the filter saves
    nothing and adds only the cheap O(k * L) Rabin-Karp pass.

Naive baseline (run_naive), for the runtime comparison
    No filter, no hashing, nothing precomputed per document:
        (d(d-1)/2) * [ O(L^2 * w) phrase matching + O(L^2) LCS ] = O(d^2 * L^2 * w)

Scores are containment (how much of the SHORTER document is in the other):
on real student answers, symmetric scores gave a short answer copied whole
from a longer source only about 0.4. Documents shorter than
config.CONTAINMENT_MIN_WORDS are scored as if they had that many words, so a
handful of common words cannot look like a full copy.

Shared text (step 1b, prepare_batch): phrases (w-word windows) that appear in
nearly every submission (the assignment question, a course name in every
header) or in a template file the teacher uploads are removed from every
document before comparison, O(d * L). Otherwise they raise every pair's score.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable, Iterator

import config
from algorithms.hashing import encode_tokens
from algorithms.lcs import (
    LCSResult,
    lcs_alignment,
    lcs_length_optimized,
    lcs_similarity_from_length,
)
from algorithms.naive import naive_similarity
from algorithms.phrases import merge_matches
from algorithms.rabin_karp import (
    document_windows,
    rabin_karp_filter,
    rabin_karp_score,
    rabin_karp_similarity,
)
from models import (
    AnalysisResult,
    AnalysisSettings,
    Document,
    PairResult,
    PairScores,
)
from preprocessing.extractors import extract_text
from preprocessing.normalizer import preprocess
from ranking.groups import find_copy_groups
from ranking.ranker import rank_pairs
from ranking.scoring import combined_score, is_suspicious, validate_weights


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


# ---- containment scores with the short-document guard ----------------------

MIN_WORDS = config.CONTAINMENT_MIN_WORDS


def _min_windows(k: int) -> int:
    """Windows of length k in a document of MIN_WORDS words."""
    return max(1, MIN_WORDS - k + 1)


def screen_score(a: Document, b: Document, settings: AnalysisSettings) -> float:
    """Rabin-Karp score from the precomputed window hashes. Time O(n + m)."""
    return rabin_karp_score(a.windows, a.window_set, b.windows, b.window_set,
                            _min_windows(settings.phrase_length))


def lcs_score(length: int, a: Document, b: Document) -> float:
    """LCS / min(m, n), with the short-document guard. Time O(1)."""
    return lcs_similarity_from_length(length, a.length, b.length, MIN_WORDS)


# ---- settings ------------------------------------------------------------

def validate_settings(settings: AnalysisSettings) -> AnalysisSettings:
    """Check every setting and return a copy with validated weights.

    Raises:
        ValueError: With a message naming the invalid setting.

    Time:  O(1).
    """
    if settings.phrase_length < 1:
        raise ValueError("phrase_length must be at least 1")
    for name in ("filter_threshold", "suspicious_threshold"):
        value = getattr(settings, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
    if settings.top is not None and settings.top < 1:
        # 0 would return an empty ranking, which looks like "no results".
        raise ValueError(f"top_k (show top) must be at least 1, got {settings.top}")
    return replace(settings, weights=validate_weights(settings.weights))


# ---- step 1: per-document preparation ------------------------------------

def _with_windows(doc: Document, k: int) -> Document:
    """Fill in the document's window hashes and their set. Time O(L)."""
    doc.windows = document_windows(doc.codes, k)
    doc.window_set = set(doc.windows)
    return doc


def prepare_document(doc_id: int, filename: str, text: str,
                     settings: AnalysisSettings) -> Document:
    """Tokens, offsets, word codes and window hashes of one document's text.

    Time:  O(L).
    Space: O(L).
    """
    tokens, offsets = preprocess(text, remove_stopwords=settings.remove_stopwords)
    doc = Document(doc_id=doc_id, filename=filename, raw_text=text,
                   tokens=tokens, offsets=offsets, codes=encode_tokens(tokens))
    return _with_windows(doc, settings.phrase_length)


def load_document(doc_id: int, filename: str, data: bytes,
                  settings: AnalysisSettings) -> Document:
    """Extract text from an uploaded file, then prepare_document.

    Raises:
        ExtractionError: If the file type is unsupported or the file is corrupt.

    Time:  O(B + L), B = file size.
    Space: O(B + L).
    """
    return prepare_document(doc_id, filename, extract_text(filename, data), settings)


def load_documents(files: Iterable[tuple[str, bytes]],
                   settings: AnalysisSettings) -> list[Document]:
    """Prepare every uploaded file; doc_id = upload position.

    Time:  O(d * L).
    Space: O(d * L).
    """
    return [load_document(i, name, data, settings)
            for i, (name, data) in enumerate(files)]


def window_hashes(text: str, settings: AnalysisSettings) -> set[int]:
    """All phrase (window) hashes of a text, used for template files. Time O(L)."""
    tokens, _ = preprocess(text, remove_stopwords=settings.remove_stopwords)
    return set(document_windows(encode_tokens(tokens), settings.phrase_length))


def common_phrases(documents: list[Document]) -> set[int]:
    """Phrase hashes found in at least config.COMMON_TEXT_SHARE of the documents.

    Text that (nearly) every student has, such as the assignment question
    pasted at the top or the course name in each page header, is not evidence
    of copying between two students, but it raises every pair's score.
    Needs at least config.COMMON_TEXT_MIN_DOCS documents; with fewer, "most
    documents" means too few to be sure the text is a shared template.

    Trade-off: if 80% or more of a class copied the same passage, that
    passage is treated as shared text too. The teacher can turn this off.

    Time:  O(d * L) to count each document's distinct phrases once.
    Space: O(d * L) for the counter.
    """
    d = len(documents)
    if d < config.COMMON_TEXT_MIN_DOCS:
        return set()
    counts: Counter[int] = Counter()
    for doc in documents:
        counts.update(doc.window_set)
    needed = config.COMMON_TEXT_SHARE * d
    return {h for h, c in counts.items() if c >= needed}


def strip_phrases(doc: Document, ignored: set[int], settings: AnalysisSettings) -> Document:
    """Remove every word covered by an ignored phrase; keep the rest (with
    their original character offsets, so highlighting still lines up).

    Time:  O(L): one pass over the window hashes and one to mark covered words.
    Space: O(L).
    """
    w = settings.phrase_length
    if not ignored or not doc.windows:
        return doc
    covered = [False] * doc.length
    for start, h in enumerate(doc.windows):
        if h in ignored:
            for i in range(start, start + w):
                covered[i] = True
    if not any(covered):
        return doc
    keep = [i for i in range(doc.length) if not covered[i]]
    stripped = replace(doc, tokens=[doc.tokens[i] for i in keep],
                       offsets=[doc.offsets[i] for i in keep],
                       codes=[doc.codes[i] for i in keep])
    return _with_windows(stripped, w)


def prepare_batch(texts: list[tuple[str, str]], settings: AnalysisSettings,
                  template_texts: Iterable[str] = (),
                  ignored: set[int] | None = None) -> tuple[list[Document], set[int]]:
    """Prepare a batch and remove shared text from every document.

    Args:
        texts: (filename, text) per submission; doc_id = position.
        settings: Analysis settings (phrase_length, remove_stopwords,
            ignore_common_text).
        template_texts: Texts whose phrases must be ignored (the assignment
            question, a starter file).
        ignored: A known set of ignored phrase hashes (the stateless pair
            view passes the set the ranking used); skips the detection.

    Returns:
        (documents, ignored phrase hashes).

    Time:  O(d * L).
    Space: O(d * L).
    """
    docs = [prepare_document(i, name, text, settings) for i, (name, text) in enumerate(texts)]
    if ignored is None:
        ignored = set()
        for text in template_texts:
            ignored |= window_hashes(text, settings)
        if settings.ignore_common_text:
            ignored |= common_phrases(docs)
    if ignored:
        docs = [strip_phrases(doc, ignored, settings) for doc in docs]
    return docs, ignored


def generate_pairs(d: int) -> Iterator[tuple[int, int]]:
    """Yield every unordered pair (i, j) with 0 <= i < j < d.

    Time:  O(d^2) in total (k = d(d-1)/2 pairs).
    Space: O(1) (generator).
    """
    for i in range(d):
        for j in range(i + 1, d):
            yield i, j


# ---- steps 2-4: scoring ---------------------------------------------------

def skipped_pair(a: Document, b: Document, rabin_karp: float,
                 settings: AnalysisSettings) -> PairResult:
    """Result for a pair below the filter threshold: Rabin-Karp score only, no LCS.

    Time:  O(1).
    """
    scores = PairScores(rabin_karp=rabin_karp)
    scores.combined = combined_score(scores, settings.weights)
    return PairResult(a_id=a.doc_id, b_id=b.doc_id, scores=scores, filtered=True,
                      suspicious=is_suspicious(scores.combined, settings.suspicious_threshold))


def score_candidate(a: Document, b: Document, settings: AnalysisSettings) -> PairResult:
    """Full scoring of a pair that passed the filter.

    Rabin-Karp with verification gives the phrase score and the shared
    passages to highlight; LCS (two-row version, length only) gives the
    order-aware score.

    Time:  O(m + n) average for Rabin-Karp + O(m * n) for LCS = O(m * n).
    Space: O(m + n).
    """
    phrases = rabin_karp_similarity(a.tokens, b.tokens, settings.phrase_length,
                                    a.codes, b.codes, _min_windows(settings.phrase_length))
    lcs = lcs_score(lcs_length_optimized(a.tokens, b.tokens), a, b)
    scores = PairScores(rabin_karp=phrases.score, lcs=lcs)
    scores.combined = combined_score(scores, settings.weights)
    return PairResult(a_id=a.doc_id, b_id=b.doc_id, scores=scores, filtered=False,
                      suspicious=is_suspicious(scores.combined, settings.suspicious_threshold),
                      matches=merge_matches(phrases.matches, settings.phrase_length))


def score_pair(a: Document, b: Document, settings: AnalysisSettings) -> PairResult:
    """Steps 2-4 for one pair: Rabin-Karp screen, then either skip LCS or score fully.

    Time:  O(L) if skipped, O(m * n) otherwise.
    """
    screened = screen_score(a, b, settings)
    if screened < settings.filter_threshold:
        return skipped_pair(a, b, screened, settings)
    return score_candidate(a, b, settings)


# ---- full runs -------------------------------------------------------------

def run_optimized(documents: list[Document],
                  settings: AnalysisSettings | None = None,
                  ignored: set[int] | None = None) -> AnalysisResult:
    """Compare all pairs with Rabin-Karp + LCS, rank them, and find copy groups.

    Args:
        documents: Prepared documents (prepare_document / prepare_batch),
            with doc_id equal to their position in the list.
        settings: Analysis settings (defaults if None).
        ignored: The shared-text phrases prepare_batch removed, recorded in
            the result so the pair view can remove the same ones.

    Returns:
        AnalysisResult with ranked pairs, copy groups and stats (counts,
        timings in ms).

    Time:  O(d^2 * L + p * L^2 + k log k); see the module docstring.
    Space: O(k + d * L).
    """
    settings = validate_settings(settings or AnalysisSettings())
    started = time.perf_counter()

    # Step 2: Rabin-Karp on every pair, using the window hashes from step 1.
    t = time.perf_counter()
    screened = rabin_karp_filter([doc.windows for doc in documents],
                                 [doc.window_set for doc in documents],
                                 settings.filter_threshold, _min_windows(settings.phrase_length))
    filter_ms = _ms_since(t)

    # Steps 3-4: verified Rabin-Karp + LCS for candidates, Rabin-Karp only for the rest.
    t = time.perf_counter()
    results: list[PairResult] = []
    for i, j, _ in screened.candidates:
        results.append(score_candidate(documents[i], documents[j], settings))
    for i, j, rabin_karp in screened.skipped:
        results.append(skipped_pair(documents[i], documents[j], rabin_karp, settings))
    scoring_ms = _ms_since(t)

    # Step 5: rank.
    t = time.perf_counter()
    ranked = rank_pairs(results, settings.top)
    ranking_ms = _ms_since(t)

    # Step 6: copy groups.
    t = time.perf_counter()
    groups = find_copy_groups(len(documents), results)
    groups_ms = _ms_since(t)

    stats = {
        "documents": len(documents),
        "pairs": screened.total_pairs,
        "candidates": len(screened.candidates),
        "filtered": len(screened.skipped),
        "suspicious": sum(1 for r in results if r.suspicious),
        "groups": len(groups),
        "ignored_phrases": len(ignored or ()),
        "filter_ms": filter_ms,
        "scoring_ms": scoring_ms,
        "ranking_ms": ranking_ms,
        "groups_ms": groups_ms,
        "total_ms": _ms_since(started),
    }
    return AnalysisResult(documents=documents, pairs=ranked, settings=settings, stats=stats,
                          groups=groups, ignored_phrases=set(ignored or ()))


def run_naive(documents: list[Document],
              settings: AnalysisSettings | None = None) -> AnalysisResult:
    """Baseline: every pair gets brute-force phrase matching and LCS.
    No filter, no hashing, nothing precomputed per document.

    It computes the same two scores as run_optimized, so with
    filter_threshold = 0 both runs give identical scores (tested), and only
    the running time differs.

    Time:  O(d^2 * L^2 * w).
    Space: O(k + L).
    """
    settings = validate_settings(settings or AnalysisSettings())
    started = time.perf_counter()
    results: list[PairResult] = []
    for i, j in generate_pairs(len(documents)):
        a, b = documents[i], documents[j]
        phrases = naive_similarity(a.tokens, b.tokens, settings.phrase_length,
                                   _min_windows(settings.phrase_length))
        lcs_sim = lcs_score(lcs_length_optimized(a.tokens, b.tokens), a, b)
        scores = PairScores(rabin_karp=phrases.score, lcs=lcs_sim)
        scores.combined = combined_score(scores, settings.weights)
        results.append(PairResult(
            a_id=a.doc_id, b_id=b.doc_id, scores=scores,
            suspicious=is_suspicious(scores.combined, settings.suspicious_threshold),
            matches=merge_matches(phrases.matches, settings.phrase_length)))
    scoring_ms = _ms_since(started)

    t = time.perf_counter()
    ranked = rank_pairs(results, settings.top)
    groups = find_copy_groups(len(documents), results)
    stats = {
        "documents": len(documents),
        "pairs": len(results),
        "candidates": len(results),
        "filtered": 0,
        "suspicious": sum(1 for r in results if r.suspicious),
        "groups": len(groups),
        "filter_ms": 0.0,
        "scoring_ms": scoring_ms,
        "ranking_ms": _ms_since(t),
        "total_ms": _ms_since(started),
    }
    return AnalysisResult(documents=documents, pairs=ranked, settings=settings, stats=stats,
                          groups=groups)


# ---- detail view -----------------------------------------------------------

@dataclass
class PairDetail:
    """Full comparison of one pair for the side-by-side view."""

    result: PairResult      # scores + Rabin-Karp passages
    lcs: LCSResult          # LCS with matched word positions


def pair_detail(a: Document, b: Document,
                settings: AnalysisSettings | None = None) -> PairDetail:
    """Full comparison of one pair, never filtered, with LCS backtracking.

    Called only when the teacher opens a pair, so the O(m * n) table (or
    Hirschberg for very long documents) is paid for one pair, not for all k.

    Time:  O(m * n).
    Space: O(m * n) under config.LCS_MAX_TABLE_CELLS, otherwise O(m + n).
    """
    settings = validate_settings(settings or AnalysisSettings())
    phrases = rabin_karp_similarity(a.tokens, b.tokens, settings.phrase_length,
                                    a.codes, b.codes, _min_windows(settings.phrase_length))
    lcs = lcs_alignment(a.tokens, b.tokens)
    lcs.similarity = lcs_score(lcs.length, a, b)
    scores = PairScores(rabin_karp=phrases.score, lcs=lcs.similarity)
    scores.combined = combined_score(scores, settings.weights)
    result = PairResult(a_id=a.doc_id, b_id=b.doc_id, scores=scores,
                        filtered=phrases.score < settings.filter_threshold,
                        suspicious=is_suspicious(scores.combined, settings.suspicious_threshold),
                        matches=merge_matches(phrases.matches, settings.phrase_length))
    return PairDetail(result=result, lcs=lcs)

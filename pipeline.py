"""Orchestrates the full analysis: documents in, ranked pairs out.

Notation
    d  number of documents        k = d(d-1)/2 number of pairs
    L  words per document (avg)   w = phrase length for Rabin-Karp
    n  n-gram size                p = pairs that pass the Jaccard filter

Steps and cost (run_optimized)
    1. Per document, once: tokens, word codes, n-gram set       O(d * L)
    2. Every pair: Jaccard on precomputed sets                 k * O(L)
    3. Pairs with Jaccard >= threshold: Rabin-Karp + LCS       p * O(L + L^2)
    4. Final score = w_lcs*LCS + w_rk*RK + w_j*Jaccard          k * O(1)
    5. Rank with Merge Sort or the max-heap                    O(k log k)

Total complexity
    Without the filter every pair pays the full per-pair cost:
        (d(d-1)/2) * [ O(L) Jaccard + O(L) Rabin-Karp + O(L^2) LCS ]
        = O(d^2 * L^2)
    With the filter only p pairs pay for LCS:
        O(d*L) + k*O(L) + p*O(L^2) + O(k log k)
        = O(d^2 * L  +  p * L^2  +  d^2 log d)
    The LCS term is what dominates, and the filter shrinks it from k*L^2 to
    p*L^2. If a fraction f = p/k of pairs pass, LCS work drops by a factor
    of 1/f: e.g. 40 of 19,900 pairs at d = 200 is f = 0.2%, about 500x less
    LCS work. In the worst case (every pair similar, p = k) the filter saves
    nothing and adds only the cheap O(k * L) Jaccard pass.

Naive baseline (run_naive), for the runtime comparison
    No filter, no hashing, nothing precomputed per document:
        (d(d-1)/2) * [ O(L*n) Jaccard + O(L^2 * w) phrase matching + O(L^2) LCS ]
        = O(d^2 * L^2 * w)

Scores are containment (how much of the SHORTER document is in the other):
on real student answers, the earlier symmetric scores gave a short answer
copied whole from a longer source only about 0.4. Documents shorter than
config.CONTAINMENT_MIN_WORDS are scored as if they had that many words, so a
handful of common words cannot look like a full copy.

Shared text (step 1b, prepare_batch): word n-grams that appear in nearly
every submission (the assignment question, a course name in every header)
or in a template file the teacher uploads are removed from every document
before comparison, O(d * L). Otherwise they raise the score of every pair.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable, Iterator

import config
from algorithms.hashing import encode_tokens, rolling_window_hashes
from algorithms.lcs import (
    LCSResult,
    lcs_alignment,
    lcs_length_optimized,
    lcs_similarity_from_length,
)
from algorithms.naive import naive_containment, naive_similarity
from algorithms.ngram import build_fingerprint, containment_similarity, ngram_filter
from algorithms.phrases import merge_matches
from algorithms.rabin_karp import rabin_karp_similarity
from models import (
    AnalysisResult,
    AnalysisSettings,
    Document,
    PairResult,
    PairScores,
)
from preprocessing.extractors import extract_text
from preprocessing.normalizer import preprocess
from ranking.ranker import RANKING_METHODS, rank_pairs
from ranking.scoring import combined_score, is_suspicious, validate_weights


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


# ---- containment scores with the short-document guard ----------------------

MIN_WORDS = config.CONTAINMENT_MIN_WORDS


def _min_windows(k: int) -> int:
    """Windows of length k in a document of MIN_WORDS words."""
    return max(1, MIN_WORDS - k + 1)


def ngram_score(a: Document, b: Document, settings: AnalysisSettings) -> float:
    """Containment of the two n-gram fingerprints. Time O(min(|A|, |B|))."""
    return containment_similarity(a.fingerprint, b.fingerprint,
                                  _min_windows(settings.ngram_size))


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
    if settings.ngram_size < 1:
        raise ValueError("ngram_size must be at least 1")
    if settings.phrase_length < 1:
        raise ValueError("phrase_length must be at least 1")
    for name in ("filter_threshold", "suspicious_threshold"):
        value = getattr(settings, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
    if settings.ranking_method not in RANKING_METHODS:
        raise ValueError(f"ranking_method must be one of {RANKING_METHODS}")
    if settings.top is not None and settings.top < 1:
        # 0 would return an empty ranking, which looks like "no results".
        raise ValueError(f"top_k (show top) must be at least 1, got {settings.top}")
    return replace(settings, weights=validate_weights(settings.weights))


# ---- step 1: per-document preparation ------------------------------------

def prepare_document(doc_id: int, filename: str, text: str,
                     settings: AnalysisSettings) -> Document:
    """Tokens, offsets, word codes and n-gram set of one document's text.

    Time:  O(L).
    Space: O(L).
    """
    tokens, offsets = preprocess(text, remove_stopwords=settings.remove_stopwords)
    codes = encode_tokens(tokens)
    return Document(doc_id=doc_id, filename=filename, raw_text=text,
                    tokens=tokens, offsets=offsets, codes=codes,
                    fingerprint=build_fingerprint(tokens, settings.ngram_size, codes))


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
    """All word n-gram hashes of a text (used for template files). Time O(L)."""
    tokens, _ = preprocess(text, remove_stopwords=settings.remove_stopwords)
    return set(rolling_window_hashes(encode_tokens(tokens), settings.ngram_size)) \
        if len(tokens) >= settings.ngram_size else set()


def common_ngrams(documents: list[Document], settings: AnalysisSettings) -> set[int]:
    """N-gram hashes found in at least config.COMMON_TEXT_SHARE of the documents.

    Text that (nearly) every student has, such as the assignment question
    pasted at the top or the course name in each page header, is not evidence
    of copying between two students, but it raises every pair's score.
    Needs at least config.COMMON_TEXT_MIN_DOCS documents; with fewer, "most
    documents" means too few to be sure the text is a shared template.

    Trade-off: if 80% or more of a class copied the same passage, that
    passage is treated as shared text too. The teacher can turn this off.

    Time:  O(d * L) to count each document's distinct n-grams once.
    Space: O(d * L) for the counter.
    """
    d = len(documents)
    if d < config.COMMON_TEXT_MIN_DOCS:
        return set()
    counts: Counter[int] = Counter()
    for doc in documents:
        if doc.length >= settings.ngram_size:
            counts.update(doc.fingerprint)
    needed = config.COMMON_TEXT_SHARE * d
    return {h for h, c in counts.items() if c >= needed}


def strip_ngrams(doc: Document, ignored: set[int], settings: AnalysisSettings) -> Document:
    """Remove every word covered by an ignored n-gram; keep the rest (with
    their original character offsets, so highlighting still lines up).

    Time:  O(L): one rolling-hash pass and one pass to mark covered words.
    Space: O(L).
    """
    n = settings.ngram_size
    if not ignored or doc.length < n:
        return doc
    covered = [False] * doc.length
    for start, h in enumerate(rolling_window_hashes(doc.codes, n)):
        if h in ignored:
            for i in range(start, start + n):
                covered[i] = True
    if not any(covered):
        return doc
    keep = [i for i in range(doc.length) if not covered[i]]
    tokens = [doc.tokens[i] for i in keep]
    codes = [doc.codes[i] for i in keep]
    return replace(doc, tokens=tokens, offsets=[doc.offsets[i] for i in keep], codes=codes,
                   fingerprint=build_fingerprint(tokens, n, codes))


def prepare_batch(texts: list[tuple[str, str]], settings: AnalysisSettings,
                  template_texts: Iterable[str] = (),
                  ignored: set[int] | None = None) -> tuple[list[Document], set[int]]:
    """Prepare a batch and remove shared text from every document.

    Args:
        texts: (filename, text) per submission; doc_id = position.
        settings: Analysis settings (ngram_size, remove_stopwords,
            ignore_common_text).
        template_texts: Texts whose phrases must be ignored (the assignment
            question, a starter file).
        ignored: A known set of ignored n-gram hashes (the stateless pair
            view passes the set the ranking used); skips the detection.

    Returns:
        (documents, ignored n-gram hashes).

    Time:  O(d * L).
    Space: O(d * L).
    """
    docs = [prepare_document(i, name, text, settings) for i, (name, text) in enumerate(texts)]
    if ignored is None:
        ignored = set()
        for text in template_texts:
            ignored |= window_hashes(text, settings)
        if settings.ignore_common_text:
            ignored |= common_ngrams(docs, settings)
    if ignored:
        docs = [strip_ngrams(doc, ignored, settings) for doc in docs]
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

def skipped_pair(a: Document, b: Document, jaccard: float,
                 settings: AnalysisSettings) -> PairResult:
    """Result for a pair below the filter threshold: Jaccard only.

    Time:  O(1).
    """
    scores = PairScores(jaccard=jaccard)
    scores.combined = combined_score(scores, settings.weights)
    return PairResult(a_id=a.doc_id, b_id=b.doc_id, scores=scores, filtered=True,
                      suspicious=is_suspicious(scores.combined, settings.suspicious_threshold))


def score_candidate(a: Document, b: Document, jaccard: float,
                    settings: AnalysisSettings) -> PairResult:
    """Full scoring of a pair that passed the filter.

    Rabin-Karp gives the phrase score and the shared passages to highlight;
    LCS (two-row version, length only) gives the order-aware score.

    Time:  O(m + n) average for Rabin-Karp + O(m * n) for LCS = O(m * n).
    Space: O(m + n).
    """
    phrases = rabin_karp_similarity(a.tokens, b.tokens, settings.phrase_length,
                                    a.codes, b.codes, _min_windows(settings.phrase_length))
    lcs = lcs_score(lcs_length_optimized(a.tokens, b.tokens), a, b)
    scores = PairScores(jaccard=jaccard, lcs=lcs, rabin_karp=phrases.score)
    scores.combined = combined_score(scores, settings.weights)
    return PairResult(a_id=a.doc_id, b_id=b.doc_id, scores=scores, filtered=False,
                      suspicious=is_suspicious(scores.combined, settings.suspicious_threshold),
                      matches=merge_matches(phrases.matches, settings.phrase_length))


def score_pair(a: Document, b: Document, settings: AnalysisSettings) -> PairResult:
    """Steps 2-4 for one pair: n-gram containment, then either skip or score fully.

    Time:  O(L) if skipped, O(m * n) otherwise.
    """
    jaccard = ngram_score(a, b, settings)
    if jaccard < settings.filter_threshold:
        return skipped_pair(a, b, jaccard, settings)
    return score_candidate(a, b, jaccard, settings)


# ---- full runs -------------------------------------------------------------

def run_optimized(documents: list[Document],
                  settings: AnalysisSettings | None = None,
                  ignored: set[int] | None = None) -> AnalysisResult:
    """Compare all pairs with the filter + hashing + DP, then rank.

    Args:
        documents: Prepared documents (prepare_document / prepare_batch),
            with doc_id equal to their position in the list.
        settings: Analysis settings (defaults if None).
        ignored: The shared-text n-grams prepare_batch removed, recorded in
            the result so the pair view can remove the same ones.

    Returns:
        AnalysisResult with ranked pairs and stats (counts, timings in ms).

    Time:  O(d^2 * L + p * L^2 + k log k); see the module docstring.
    Space: O(k + d * L).
    """
    settings = validate_settings(settings or AnalysisSettings())
    started = time.perf_counter()

    # Step 2: n-gram containment on every pair, using the sets precomputed in step 1.
    t = time.perf_counter()
    screened = ngram_filter([doc.fingerprint for doc in documents],
                            settings.filter_threshold, _min_windows(settings.ngram_size))
    filter_ms = _ms_since(t)

    # Steps 3-4: full scores for candidates, Jaccard-only scores for the rest.
    t = time.perf_counter()
    results: list[PairResult] = []
    for i, j, jaccard in screened.candidates:
        results.append(score_candidate(documents[i], documents[j], jaccard, settings))
    for i, j, jaccard in screened.skipped:
        results.append(skipped_pair(documents[i], documents[j], jaccard, settings))
    scoring_ms = _ms_since(t)

    # Step 5: rank.
    t = time.perf_counter()
    ranked = rank_pairs(results, settings.ranking_method, settings.top)
    ranking_ms = _ms_since(t)

    stats = {
        "documents": len(documents),
        "pairs": screened.total_pairs,
        "candidates": len(screened.candidates),
        "filtered": len(screened.skipped),
        "suspicious": sum(1 for r in results if r.suspicious),
        "ignored_ngrams": len(ignored or ()),
        "filter_ms": filter_ms,
        "scoring_ms": scoring_ms,
        "ranking_ms": ranking_ms,
        "total_ms": _ms_since(started),
    }
    return AnalysisResult(documents=documents, pairs=ranked, settings=settings, stats=stats,
                          ignored_ngrams=set(ignored or ()))


def run_naive(documents: list[Document],
              settings: AnalysisSettings | None = None) -> AnalysisResult:
    """Baseline: every pair gets brute-force phrase matching, Jaccard rebuilt
    from the text, and LCS. No filter, no hashing, no precomputed n-gram sets.

    It computes the same three scores as run_optimized, so with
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
        scores = PairScores(jaccard=naive_containment(a.tokens, b.tokens, settings.ngram_size,
                                                      _min_windows(settings.ngram_size)),
                            lcs=lcs_sim, rabin_karp=phrases.score)
        scores.combined = combined_score(scores, settings.weights)
        results.append(PairResult(
            a_id=a.doc_id, b_id=b.doc_id, scores=scores,
            suspicious=is_suspicious(scores.combined, settings.suspicious_threshold),
            matches=merge_matches(phrases.matches, settings.phrase_length)))
    scoring_ms = _ms_since(started)

    t = time.perf_counter()
    ranked = rank_pairs(results, settings.ranking_method, settings.top)
    stats = {
        "documents": len(documents),
        "pairs": len(results),
        "candidates": len(results),
        "filtered": 0,
        "suspicious": sum(1 for r in results if r.suspicious),
        "filter_ms": 0.0,
        "scoring_ms": scoring_ms,
        "ranking_ms": _ms_since(t),
        "total_ms": _ms_since(started),
    }
    return AnalysisResult(documents=documents, pairs=ranked, settings=settings, stats=stats)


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
    jaccard = ngram_score(a, b, settings)
    phrases = rabin_karp_similarity(a.tokens, b.tokens, settings.phrase_length,
                                    a.codes, b.codes, _min_windows(settings.phrase_length))
    lcs = lcs_alignment(a.tokens, b.tokens)
    lcs.similarity = lcs_score(lcs.length, a, b)
    scores = PairScores(jaccard=jaccard, lcs=lcs.similarity, rabin_karp=phrases.score)
    scores.combined = combined_score(scores, settings.weights)
    result = PairResult(a_id=a.doc_id, b_id=b.doc_id, scores=scores,
                        filtered=jaccard < settings.filter_threshold,
                        suspicious=is_suspicious(scores.combined, settings.suspicious_threshold),
                        matches=merge_matches(phrases.matches, settings.phrase_length))
    return PairDetail(result=result, lcs=lcs)

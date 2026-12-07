"""Convert pipeline results into JSON-serializable dicts.

Highlight ranges are character offsets into each document's original text
(end exclusive), found through Document.offsets:
    a passage covering tokens [s, e)  ->  (offsets[s][0], offsets[e-1][1])

Example pair:
{
  "rank": 1,
  "doc_a": {"id": 0, "name": "ali.docx"},
  "doc_b": {"id": 3, "name": "sara.pdf"},
  "scores": {"rabin_karp": 0.62, "lcs": 0.74, "final": 0.692},
  "filtered": false,
  "suspicious": true,
  "matches": [{"a": [120, 245], "b": [88, 213], "words": 17}, ...]
}
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from algorithms.lcs import alignment_to_spans
from models import AnalysisResult, AnalysisSettings, CopyGroup, Document, MatchSpan, PairResult

DECIMALS = 4
LCS_MIN_RUN = 3   # shortest LCS run (in words) worth highlighting in the detail view


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DECIMALS)


def span_to_char_range(doc: Document, start: int, end: int) -> tuple[int, int]:
    """Character range in doc.raw_text of tokens [start, end).

    Time:  O(1).
    """
    return doc.offsets[start][0], doc.offsets[end - 1][1]


def spans_to_char_ranges(doc: Document, spans: list[MatchSpan],
                         side: str) -> list[tuple[int, int]]:
    """Map token spans to character ranges in doc.raw_text.

    Args:
        doc: The document the spans refer to.
        spans: Matched passages.
        side: "a" to use a_start/a_end, "b" to use b_start/b_end.

    Time:  O(s), s = len(spans).
    Space: O(s).
    """
    if side not in ("a", "b"):
        raise ValueError("side must be 'a' or 'b'")
    if side == "a":
        return [span_to_char_range(doc, s.a_start, s.a_end) for s in spans]
    return [span_to_char_range(doc, s.b_start, s.b_end) for s in spans]


def match_to_dict(span: MatchSpan, doc_a: Document, doc_b: Document) -> dict[str, Any]:
    """One shared passage: its character range in each document and its length.

    Time:  O(1).
    """
    return {"a": list(span_to_char_range(doc_a, span.a_start, span.a_end)),
            "b": list(span_to_char_range(doc_b, span.b_start, span.b_end)),
            "words": span.length}


def document_to_dict(doc: Document) -> dict[str, Any]:
    """{id, name, words}. Time O(1)."""
    return {"id": doc.doc_id, "name": doc.filename, "words": doc.length}


def pair_to_dict(result: PairResult, documents: list[Document],
                 rank: int) -> dict[str, Any]:
    """JSON-ready summary of one ranked pair.

    lcs is null for pairs skipped by the Rabin-Karp filter.

    Time:  O(s), s = number of matched passages.
    """
    doc_a, doc_b = documents[result.a_id], documents[result.b_id]
    s = result.scores
    return {
        "rank": rank,
        "doc_a": {"id": doc_a.doc_id, "name": doc_a.filename},
        "doc_b": {"id": doc_b.doc_id, "name": doc_b.filename},
        "scores": {"rabin_karp": _round(s.rabin_karp), "lcs": _round(s.lcs),
                   "final": _round(s.combined)},
        "filtered": result.filtered,
        "suspicious": result.suspicious,
        "matches": [match_to_dict(span, doc_a, doc_b) for span in result.matches],
    }


def group_to_dict(group: CopyGroup, documents: list[Document], number: int) -> dict[str, Any]:
    """One copy group: its members (id and name), size, links and best score.

    Time:  O(size of the group).
    """
    return {
        "group": number,
        "members": [{"id": i, "name": documents[i].filename} for i in group.members],
        "size": group.size,
        "links": group.links,
        "max_score": _round(group.max_score),
    }


def settings_to_dict(settings: AnalysisSettings) -> dict[str, Any]:
    """All settings fields. Time O(1)."""
    return asdict(settings)


def analysis_to_dict(analysis: AnalysisResult) -> dict[str, Any]:
    """The whole run: settings, documents, ranked pairs, copy groups, stats,
    and the shared-text phrases that were ignored.

    ignored_phrases are decimal strings: the hashes go up to 2^61, more than a
    JavaScript number holds exactly, and the pair view must send them back
    unchanged.

    Time:  O(k + d + total matched passages + ignored phrases).
    """
    return {
        "settings": settings_to_dict(analysis.settings),
        "documents": [document_to_dict(doc) for doc in analysis.documents],
        "pairs": [pair_to_dict(result, analysis.documents, rank)
                  for rank, result in enumerate(analysis.pairs, start=1)],
        "groups": [group_to_dict(g, analysis.documents, n)
                   for n, g in enumerate(analysis.groups, start=1)],
        "stats": dict(analysis.stats),
        "ignored_phrases": [str(h) for h in sorted(analysis.ignored_phrases)],
    }


# ---- detail view: text split into plain and highlighted segments ---------

def merge_ranges(ranges: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge overlapping (start, end, match_id) ranges; the earlier id wins.

    Uses the hand-written merge_sort to order ranges by start.

    Time:  O(s log s).
    Space: O(s).
    """
    from ranking.merge_sort import merge_sort

    ordered = merge_sort(ranges, key=lambda r: (-r[0], -r[1]))   # ascending start
    merged: list[tuple[int, int, int]] = []
    for start, end, match_id in ordered:
        if merged and start <= merged[-1][1]:
            last_start, last_end, last_id = merged[-1]
            merged[-1] = (last_start, max(last_end, end), last_id)
        else:
            merged.append((start, end, match_id))
    return merged


def build_segments(text: str, ranges: list[tuple[int, int, int]]
                   ) -> list[dict[str, Any]]:
    """Split text into alternating plain and highlighted segments.

    Args:
        text: Original document text.
        ranges: (start, end, match_id) character ranges to highlight.

    Returns:
        [{"text": str, "match": bool, "match_id": int | None}, ...]; joining
        the texts in order reproduces the original text exactly.

    Time:  O(L + s log s).
    Space: O(L).
    """
    segments: list[dict[str, Any]] = []
    position = 0
    for start, end, match_id in merge_ranges(ranges):
        if start > position:
            segments.append({"text": text[position:start], "match": False, "match_id": None})
        segments.append({"text": text[start:end], "match": True, "match_id": match_id})
        position = end
    if position < len(text):
        segments.append({"text": text[position:], "match": False, "match_id": None})
    return segments


def pair_detail_to_dict(detail: Any, doc_a: Document, doc_b: Document) -> dict[str, Any]:
    """Side-by-side view: both texts as highlight segments, plus scores.

    Rabin-Karp passages are the highlights (match_id t links passage t in A
    to passage t in B). LCS runs of at least LCS_MIN_RUN words are returned
    separately as character ranges, so the frontend can show them too.

    Args:
        detail: pipeline.PairDetail.
        doc_a, doc_b: The two documents.

    Time:  O(L_a + L_b + s log s).
    """
    spans = detail.result.matches
    a_ranges = [(*span_to_char_range(doc_a, s.a_start, s.a_end), t) for t, s in enumerate(spans)]
    b_ranges = [(*span_to_char_range(doc_b, s.b_start, s.b_end), t) for t, s in enumerate(spans)]
    lcs_spans = alignment_to_spans(detail.lcs.a_indices, detail.lcs.b_indices, LCS_MIN_RUN)
    return {
        "doc_a": {**document_to_dict(doc_a), "text": doc_a.raw_text,
                  "segments": build_segments(doc_a.raw_text, a_ranges)},
        "doc_b": {**document_to_dict(doc_b), "text": doc_b.raw_text,
                  "segments": build_segments(doc_b.raw_text, b_ranges)},
        "scores": {"rabin_karp": _round(detail.result.scores.rabin_karp),
                   "lcs": _round(detail.result.scores.lcs),
                   "final": _round(detail.result.scores.combined)},
        "matches": [match_to_dict(s, doc_a, doc_b) for s in spans],
        "lcs": {"length": detail.lcs.length, "method": detail.lcs.method,
                "runs": [match_to_dict(s, doc_a, doc_b) for s in lcs_spans]},
    }

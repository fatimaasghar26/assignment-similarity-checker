"""End-to-end tests for pipeline.py and report.py."""

import json
from dataclasses import replace

import pytest

from models import AnalysisSettings
from pipeline import (
    generate_pairs,
    load_documents,
    pair_detail,
    prepare_document,
    run_naive,
    run_optimized,
    screen_score,
)
from preprocessing.normalizer import preprocess
from report import analysis_to_dict, build_segments, pair_detail_to_dict, pair_to_dict

ORIGINAL = """Merge sort is a divide and conquer algorithm. It divides the array into
two halves, sorts each half recursively, and then merges the two sorted halves.
The merge step takes linear time, so the running time is O(n log n) in every case."""

COPIED = """Merge sort is a well known divide and conquer algorithm. It divides the
array into two halves, sorts each half recursively and merges the two sorted
halves. Because merging takes linear time the running time is O(n log n)."""

HASHING = """A hash table stores keys in buckets chosen by a hash function. Lookups
take constant time on average, but collisions must be resolved by chaining or
open addressing when two keys land in the same bucket."""

NETWORKS = """The transport layer provides reliable delivery using acknowledgements,
retransmission timers and sliding windows, while routers forward packets
between networks according to their routing tables."""

TEXTS = [("ali.txt", ORIGINAL), ("sara.txt", COPIED),
         ("bilal.txt", HASHING), ("hina.txt", NETWORKS)]


def build(settings=None, texts=TEXTS):
    settings = settings or AnalysisSettings()
    return [prepare_document(i, name, text, settings) for i, (name, text) in enumerate(texts)]


@pytest.fixture
def docs():
    return build()


@pytest.fixture
def analysis(docs):
    return run_optimized(docs)


# ---- structure -----------------------------------------------------------

@pytest.mark.parametrize("d", [0, 1, 2, 5, 10])
def test_generate_pairs_count(d):
    pairs = list(generate_pairs(d))
    assert len(pairs) == d * (d - 1) // 2
    assert len(set(pairs)) == len(pairs) and all(i < j for i, j in pairs)


def test_every_pair_is_ranked_once(analysis):
    ids = [(p.a_id, p.b_id) for p in analysis.pairs]
    assert sorted(ids) == list(generate_pairs(4))
    assert analysis.stats["pairs"] == 6
    assert analysis.stats["candidates"] + analysis.stats["filtered"] == 6


def test_copied_pair_ranks_first_and_is_suspicious(analysis):
    top = analysis.pairs[0]
    assert (top.a_id, top.b_id) == (0, 1)
    assert top.suspicious and not top.filtered
    assert top.scores.combined > 0.5
    assert all(not p.suspicious for p in analysis.pairs[1:])


def test_scores_are_in_range_and_ranked(analysis):
    finals = [p.scores.combined for p in analysis.pairs]
    assert finals == sorted(finals, reverse=True)
    for p in analysis.pairs:
        for value in (p.scores.lcs, p.scores.rabin_karp, p.scores.combined):
            assert value is None or 0.0 <= value <= 1.0


def test_final_score_uses_the_weights(analysis):
    w = analysis.settings.weights
    top = analysis.pairs[0].scores
    assert top.combined == pytest.approx(
        w["lcs"] * top.lcs + w["rabin_karp"] * top.rabin_karp)


def test_filtered_pairs_skip_lcs(analysis):
    filtered = [p for p in analysis.pairs if p.filtered]
    assert filtered, "unrelated documents should be filtered"
    for p in filtered:
        assert p.scores.rabin_karp < analysis.settings.filter_threshold
        assert p.scores.lcs is None and p.matches == []
        assert p.scores.combined == pytest.approx(
            analysis.settings.weights["rabin_karp"] * p.scores.rabin_karp)


def test_screening_score_equals_verified_rabin_karp(docs):
    # The filter's score (hash lookups only) must equal the verified score.
    settings = AnalysisSettings(filter_threshold=0.0)
    for p in run_optimized(docs, settings).pairs:
        a, b = docs[p.a_id], docs[p.b_id]
        assert screen_score(a, b, settings) == pytest.approx(p.scores.rabin_karp)


def test_copy_groups_are_found(analysis):
    assert [g.members for g in analysis.groups] == [[0, 1]]
    assert analysis.stats["groups"] == 1


# ---- filter threshold and naive baseline ---------------------------------

def test_threshold_zero_scores_every_pair(docs):
    result = run_optimized(docs, AnalysisSettings(filter_threshold=0.0))
    assert result.stats["filtered"] == 0
    assert all(p.scores.lcs is not None for p in result.pairs)


def test_threshold_one_filters_all_but_identical():
    texts = TEXTS + [("copy.txt", ORIGINAL)]
    result = run_optimized(build(texts=texts), AnalysisSettings(filter_threshold=1.0))
    kept = [(p.a_id, p.b_id) for p in result.pairs if not p.filtered]
    assert kept == [(0, 4)]
    assert result.pairs[0].scores.combined == pytest.approx(1.0)


def test_naive_and_optimized_agree_without_filter(docs):
    settings = AnalysisSettings(filter_threshold=0.0)
    fast = {(p.a_id, p.b_id): p for p in run_optimized(docs, settings).pairs}
    slow = {(p.a_id, p.b_id): p for p in run_naive(docs, settings).pairs}
    assert fast.keys() == slow.keys()
    for key in fast:
        f, s = fast[key].scores, slow[key].scores
        assert (f.lcs, f.rabin_karp) == pytest.approx((s.lcs, s.rabin_karp))
        assert f.combined == pytest.approx(s.combined)
        assert fast[key].matches == slow[key].matches


def test_naive_and_optimized_rank_the_same_top_pair(docs):
    assert (run_naive(docs).pairs[0].a_id, run_naive(docs).pairs[0].b_id) == \
        (run_optimized(docs).pairs[0].a_id, run_optimized(docs).pairs[0].b_id)


# ---- ranking options -------------------------------------------------------

def test_top_returns_only_the_best_pairs(docs):
    result = run_optimized(docs, AnalysisSettings(top=2))
    assert len(result.pairs) == 2
    assert (result.pairs[0].a_id, result.pairs[0].b_id) == (0, 1)


def test_rabin_karp_only_weights(docs):
    weights = {"lcs": 0.0, "rabin_karp": 1.0}
    result = run_optimized(docs, AnalysisSettings(weights=weights))
    for p in result.pairs:
        assert p.scores.combined == pytest.approx(p.scores.rabin_karp)


@pytest.mark.parametrize("change", [
    {"weights": {"lcs": 0.5, "rabin_karp": 0.7}},
    {"filter_threshold": 1.5},
    {"suspicious_threshold": -0.1},
    {"phrase_length": 0},
    {"top": -1},
])
def test_invalid_settings_rejected(docs, change):
    with pytest.raises(ValueError):
        run_optimized(docs, replace(AnalysisSettings(), **change))


# ---- JSON output -----------------------------------------------------------

def test_result_is_json_serializable(analysis):
    data = json.loads(json.dumps(analysis_to_dict(analysis)))
    assert len(data["pairs"]) == 6
    top = data["pairs"][0]
    assert top["rank"] == 1
    assert top["doc_a"]["name"] == "ali.txt" and top["doc_b"]["name"] == "sara.txt"
    assert set(top["scores"]) == {"rabin_karp", "lcs", "final"}
    assert data["groups"] == [{"group": 1, "members": [{"id": 0, "name": "ali.txt"},
                                                         {"id": 1, "name": "sara.txt"}],
                               "size": 2, "links": 1, "max_score": top["scores"]["final"]}]
    assert top["matches"] and set(top["matches"][0]) == {"a", "b", "words"}


def test_filtered_pairs_have_null_scores_in_json(analysis):
    data = analysis_to_dict(analysis)
    filtered = [p for p in data["pairs"] if p["filtered"]]
    assert filtered and all(p["scores"]["lcs"] is None for p in filtered)


def test_match_ranges_point_at_the_same_words_in_both_documents(analysis, docs):
    top = pair_to_dict(analysis.pairs[0], docs, 1)
    for match in top["matches"]:
        a_text = docs[0].raw_text[match["a"][0]:match["a"][1]]
        b_text = docs[1].raw_text[match["b"][0]:match["b"][1]]
        assert preprocess(a_text)[0] == preprocess(b_text)[0]
        assert len(preprocess(a_text)[0]) == match["words"]


# ---- detail view -----------------------------------------------------------

def test_pair_detail_segments_rebuild_the_original_text(docs):
    detail = pair_detail(docs[0], docs[1])
    data = json.loads(json.dumps(pair_detail_to_dict(detail, docs[0], docs[1])))
    for side, doc in (("doc_a", docs[0]), ("doc_b", docs[1])):
        segments = data[side]["segments"]
        assert "".join(s["text"] for s in segments) == doc.raw_text
        assert any(s["match"] for s in segments)
    assert data["lcs"]["length"] > 0 and data["lcs"]["method"] == "table"


def test_detail_scores_match_the_ranked_scores(docs, analysis):
    detail = pair_detail(docs[0], docs[1])
    assert detail.result.scores.combined == pytest.approx(analysis.pairs[0].scores.combined)


def test_build_segments_merges_overlapping_ranges():
    segments = build_segments("abcdefghij", [(2, 5, 0), (4, 7, 1), (8, 9, 2)])
    assert [(s["text"], s["match"]) for s in segments] == [
        ("ab", False), ("cdefg", True), ("h", False), ("i", True), ("j", False)]


# ---- loading uploaded files -------------------------------------------------

def test_load_documents_from_bytes():
    files = [(name, text.encode("utf-8")) for name, text in TEXTS]
    docs = load_documents(files, AnalysisSettings())
    assert [d.doc_id for d in docs] == [0, 1, 2, 3]
    assert docs[0].tokens == build()[0].tokens

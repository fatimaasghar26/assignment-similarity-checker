"""Tests for benchmarks/: dataset generator, timing helpers, accuracy, smoke run."""

import csv
import math
import random
import time

import pytest

from algorithms.rabin_karp import rabin_karp_similarity
from benchmarks.dataset_generator import (
    SYNONYMS,
    CopyParams,
    disguise,
    generate_dataset,
    write_dataset,
)
from benchmarks.run_benchmarks import evaluate_accuracy, loglog_slope, main, make_pair
from benchmarks.timing import measure, time_call, time_pairwise
from models import AnalysisSettings
from pipeline import prepare_document, run_optimized


# ---- dataset generator ------------------------------------------------------

def test_dataset_size_names_and_planted_pairs():
    ds = generate_dataset(25, seed=1)
    assert len(ds.documents) == 25
    assert ds.documents[0][0] == "student_001.txt"
    assert len(ds.planted) == 5                                   # 20% of 25
    assert all(0 <= i < j < 25 for i, j in ds.planted)
    used = [doc for pair in ds.planted for doc in pair]
    assert len(used) == len(set(used))                            # each doc in one pair at most


def test_dataset_is_reproducible():
    assert generate_dataset(10, seed=7).documents == generate_dataset(10, seed=7).documents
    assert generate_dataset(10, seed=7).documents != generate_dataset(10, seed=8).documents


def test_document_lengths_in_range():
    ds = generate_dataset(12, min_words=300, max_words=800, seed=3)
    for _, text in ds.documents:
        assert 250 <= len(text.split()) <= 850        # copies vary a little with edits


def test_planted_pairs_are_more_similar_than_others():
    ds = generate_dataset(20, seed=5)
    settings = AnalysisSettings()
    docs = [prepare_document(i, n, t, settings) for i, (n, t) in enumerate(ds.documents)]
    planted = [rabin_karp_similarity(docs[i].tokens, docs[j].tokens, 5).score for i, j in ds.planted]
    others = [rabin_karp_similarity(docs[i].tokens, docs[j].tokens, 5).score
              for i in range(20) for j in range(i + 1, 20) if (i, j) not in ds.planted]
    assert min(planted) > max(others)


def test_disguise_edits():
    rng = random.Random(0)
    words = ["use", "fast", "method", "array", "tree"] * 20
    unchanged = disguise(words, CopyParams(1.0, 0.0, 0.0, 0.0), rng)
    assert unchanged == words
    swapped = disguise(words, CopyParams(1.0, 0.0, 0.0, 1.0), rng)
    assert "utilize" in swapped and "use" not in swapped
    assert all(w in SYNONYMS.values() or w in ("array", "tree") for w in swapped)
    shorter = disguise(words, CopyParams(1.0, 0.0, 0.5, 0.0), rng)
    longer = disguise(words, CopyParams(1.0, 0.5, 0.0, 0.0), rng)
    assert len(shorter) < len(words) < len(longer)


def test_write_dataset(tmp_path):
    ds = generate_dataset(6, seed=2)
    write_dataset(ds, tmp_path)
    assert len(list(tmp_path.glob("student_*.txt"))) == 6
    with open(tmp_path / "ground_truth.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(ds.planted)


def test_make_pair_has_exact_length():
    a, b = make_pair(300, seed=1)
    assert len(a) == len(b) == 300


# ---- timing --------------------------------------------------------------------

def busy(cpu_seconds):
    """Burn CPU time (sleep would not count: the benchmarks measure CPU time).

    Waits on perf_counter, which is fine-grained; process_time only ticks every
    ~15 ms on Windows, so waiting on it would overshoot short durations.
    """
    end = time.perf_counter() + cpu_seconds
    while time.perf_counter() < end:
        pass


def test_measure_repeats_fast_functions_until_long_enough():
    calls = []
    per_call = measure(lambda: calls.append(1))
    assert len(calls) > 1 and per_call < 0.01


def test_time_call_measures_cpu_time():
    t = time_call(busy, 0.02, repeats=3)
    assert len(t.runs) == 3
    assert t.seconds == pytest.approx(0.02, rel=0.5)


def test_sleep_is_not_counted():
    t = time_call(lambda: (time.sleep(0.05), busy(0.01)), repeats=1)
    assert t.seconds < 0.04                          # wall time would be over 0.06


def test_time_pairwise_exact_when_within_budget():
    pairs = [(i, i + 1) for i in range(50)]
    t = time_pairwise(lambda i, j: busy(0.0002), pairs, budget=10, repeats=2)
    assert not t.estimated and t.sampled == 0
    assert t.seconds == pytest.approx(0.01, rel=0.6)


def test_time_pairwise_samples_when_over_budget():
    pairs = [(i, i + 1) for i in range(1000)]
    t = time_pairwise(lambda i, j: busy(0.0005), pairs, budget=0.05, repeats=1)
    assert t.estimated and 150 <= t.sampled < 1000
    assert t.seconds == pytest.approx(0.5, rel=0.5)  # ~1000 * 0.5 ms, scaled up


def test_time_pairwise_with_fewer_pairs_than_the_pilot():
    pairs = [(0, 1), (0, 2), (1, 2)]
    t = time_pairwise(lambda i, j: busy(0.002), pairs, budget=0.0001, repeats=1)
    assert not t.estimated


def test_time_pairwise_methods_share_the_same_sample():
    pairs = [(i, j) for i in range(40) for j in range(i + 1, 40)]
    seen_a, seen_b = set(), set()
    time_pairwise(lambda i, j: (seen_a.add((i, j)), busy(0.0002)), pairs, 0.01, 1, seed=3)
    time_pairwise(lambda i, j: (seen_b.add((i, j)), busy(0.0004)), pairs, 0.01, 1, seed=3)
    assert seen_a == seen_b and len(seen_a) == 150   # both timed the same 150 pairs


def test_loglog_slope():
    xs = [100, 200, 400, 800]
    assert loglog_slope(xs, [x ** 2 for x in xs]) == pytest.approx(2.0)
    assert loglog_slope(xs, [3 * x for x in xs]) == pytest.approx(1.0)


# ---- accuracy ------------------------------------------------------------------

def test_evaluate_accuracy_counts():
    ds = generate_dataset(15, seed=9)
    settings = AnalysisSettings()
    docs = [prepare_document(i, n, t, settings) for i, (n, t) in enumerate(ds.documents)]
    analysis = run_optimized(docs, settings)
    acc = evaluate_accuracy(analysis, ds.planted)
    assert acc["tp"] + acc["fn"] == len(ds.planted)
    assert 0 <= acc["precision"] <= 1 and 0 <= acc["recall"] <= 1
    assert acc["precision_at_k"] == 1.0                  # copies rank on top
    assert acc["filter_recall"] == 1.0                   # filter keeps every copy
    everything = evaluate_accuracy(analysis, ds.planted, threshold=0.0)
    assert everything["recall"] == 1.0
    assert everything["fp"] == len(analysis.pairs) - len(ds.planted)


# ---- smoke run of the whole script --------------------------------------------

def test_benchmark_script_writes_outputs(tmp_path):
    main(["--docs", "4", "6", "--lengths", "60", "120", "--repeats", "1",
          "--budget", "0.5", "--out", str(tmp_path)])
    for name in ["runtime_vs_documents.csv", "accuracy.csv", "threshold_sweep.csv",
                 "scores_largest_batch.csv", "runtime_vs_length.csv", "summary.txt",
                 "runtime_vs_documents.png", "filter_effect.png", "accuracy_vs_documents.png",
                 "threshold_sweep.png", "score_distribution.png", "runtime_vs_length.png"]:
        assert (tmp_path / name).exists(), name
    with open(tmp_path / "runtime_vs_documents.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["method"] for r in rows} == {"preprocessing", "naive", "rabin_karp", "ngram", "lcs",
                                           "pipeline_no_filter", "pipeline_filter"}
    assert all(not math.isnan(float(r["seconds"])) for r in rows)

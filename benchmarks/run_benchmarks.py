"""Run the experiments and write CSV files and graphs to results/.

Usage:
    python -m benchmarks.run_benchmarks              # full run (several minutes)
    python -m benchmarks.run_benchmarks --quick      # small sizes, about a minute

Experiment 1 - whole batches, d = 10, 25, 50, 100, 150, 200 documents
    (300-800 words each, about 20% planted plagiarised copies). Times, over
    all d(d-1)/2 pairs, averaged over 3 runs:
        naive        brute-force phrase matching            O(k * L^2 * w)
        rabin_karp   rolling-hash phrase matching           O(k * L) average
        ngram        fingerprints + Jaccard on every pair    O(d*L + k*L)
        lcs          two-row LCS on every pair               O(k * L^2)
        pipeline_no_filter   full pipeline, filter threshold 0
        pipeline_filter      full pipeline with the n-gram filter
    Preprocessing (same for every method) is timed separately.
    It also measures precision / recall on the planted pairs.

Experiment 2 - one plagiarised pair, length L = 100 ... 5000 words.
    naive, rabin_karp, ngram, lcs; fits the log-log slope of time vs L
    (about 2 for O(n*m), about 1 for O(n+m)).

Methods whose full run would exceed --budget seconds are timed on a random
sample of pairs and scaled up (estimated=True in the CSV, hollow in graphs).

Timing is CPU time of this process (see benchmarks/timing.py), and the 3
repeats are interleaved rounds over every measurement, so a slow patch on
the computer is spread over all data points. For the cleanest numbers, run
it on mains power with other programs closed.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import config
from algorithms.lcs import lcs_length_optimized
from algorithms.naive import naive_common_phrases
from algorithms.ngram import build_fingerprint, build_fingerprints, containment_similarity, ngram_filter
from algorithms.rabin_karp import find_shared_phrases
from benchmarks import plots
from benchmarks.dataset_generator import (
    CopyParams,
    generate_dataset,
    generate_sentences,
    make_plagiarised_copy,
    sentences_to_text,
)
from benchmarks.timing import measure, plan_pairs, time_plan, warm_up
from models import AnalysisResult, AnalysisSettings, Document
from pipeline import (
    _min_windows,
    generate_pairs,
    ngram_score,
    prepare_batch,
    run_optimized,
    score_candidate,
    skipped_pair,
)
from preprocessing.normalizer import preprocess
from ranking.ranker import rank_pairs

DEFAULT_DOC_COUNTS = [10, 25, 50, 100, 150, 200]
DEFAULT_LENGTHS = [100, 250, 500, 1000, 2000, 3000, 5000]
QUICK_DOC_COUNTS = [10, 25, 50]
QUICK_LENGTHS = [100, 250, 500, 1000, 2000]

METHODS = ["naive", "rabin_karp", "ngram", "lcs", "pipeline_no_filter", "pipeline_filter"]
PAIR_METHODS = ["naive", "rabin_karp", "ngram", "lcs"]
SLOPE_MIN_LENGTH = 500          # small inputs are dominated by fixed overheads


def log(message: str) -> None:
    print(message, flush=True)


# ============================================================================
# Experiment 1: number of documents
# ============================================================================

def prepare_all(texts: list[tuple[str, str]], settings: AnalysisSettings) -> list[Document]:
    """The pipeline's real preparation step, shared-text removal included."""
    return prepare_batch(texts, settings)[0]


@dataclass
class Job:
    """One quantity to measure. run() returns CPU seconds for one repeat."""

    run: Callable[[], float]
    estimated: bool = False
    sampled: int = 0


def call_job(fn: Callable[[], Any]) -> Job:
    """Measure a whole call (fast operations: repeated until 0.2 s, then averaged)."""
    return Job(run=lambda: measure(fn))


def pair_job(fn: Callable[[int, int], Any], pairs: list[tuple[int, int]],
             budget: float, seed: int) -> Job:
    """Measure fn over every pair, or over a planned sample scaled up."""
    plan = plan_pairs(fn, pairs, budget, seed=seed)
    return Job(run=lambda: time_plan(fn, plan), estimated=plan.estimated, sampled=plan.sampled)


def unfiltered_pipeline_job(docs: list[Document], pairs: list[tuple[int, int]],
                            settings: AnalysisSettings, budget: float, seed: int) -> Job:
    """Full pipeline with no filter: Jaccard on every pair + Rabin-Karp and LCS
    on every pair + ranking. Timed by component so the expensive per-pair part
    can be sampled at large d (it is the same work run_optimized does with
    filter_threshold = 0).
    """
    fingerprints = [doc.fingerprint for doc in docs]
    placeholder = [skipped_pair(docs[i], docs[j], 0.0, settings) for i, j in pairs]
    min_ngrams = _min_windows(settings.ngram_size)
    screening = call_job(lambda: ngram_filter(fingerprints, 0.0, min_ngrams))
    scoring = pair_job(
        lambda i, j: score_candidate(docs[i], docs[j], ngram_score(docs[i], docs[j], settings),
                                     settings),
        pairs, budget, seed)
    ranking = call_job(lambda: rank_pairs(placeholder, settings.ranking_method))
    return Job(run=lambda: screening.run() + scoring.run() + ranking.run(),
               estimated=scoring.estimated, sampled=scoring.sampled)


def run_rounds(jobs: dict[Any, Job], repeats: int, label: str) -> dict[Any, list[float]]:
    """Run every job once per round, `repeats` rounds.

    Interleaving the repeats (instead of 3 back-to-back runs per job) spreads
    any change in CPU speed - a laptop on battery changes clock speed all the
    time - over every job, so it cannot distort one data point.
    """
    runs: dict[Any, list[float]] = {key: [] for key in jobs}
    for round_no in range(1, repeats + 1):
        started = time.perf_counter()
        warm_up(0.5)
        for key, job in jobs.items():
            runs[key].append(job.run())
        log(f"  {label}: round {round_no}/{repeats} done in {time.perf_counter() - started:.0f} s")
    return runs


def evaluate_accuracy(analysis: AnalysisResult, planted: set[tuple[int, int]],
                      threshold: float | None = None) -> dict[str, float]:
    """Precision / recall of flagging the planted pairs.

    Args:
        analysis: A pipeline run (all pairs ranked).
        planted: The truly plagiarised (i, j) pairs.
        threshold: Final-score cut-off; defaults to the run's suspicious threshold.

    Returns:
        tp, fp, fn, precision, recall, f1 at the threshold, plus:
        precision_at_k  share of planted pairs among the top-k ranked pairs,
                        k = number of planted pairs (threshold-free)
        filter_recall   share of planted pairs that passed the n-gram filter
        min_planted / max_other   lowest planted score and highest other score
                        (min_planted > max_other means a perfect separation)
    """
    if threshold is None:
        threshold = analysis.settings.suspicious_threshold
    scores = {(p.a_id, p.b_id): p.scores.combined for p in analysis.pairs}
    flagged = {pair for pair, score in scores.items() if score >= threshold}
    tp = len(flagged & planted)
    fp = len(flagged - planted)
    fn = len(planted - flagged)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    k = len(planted)
    top_k = {(p.a_id, p.b_id) for p in analysis.pairs[:k]}
    passed = {(p.a_id, p.b_id) for p in analysis.pairs if not p.filtered}
    others = [s for pair, s in scores.items() if pair not in planted]
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "precision_at_k": len(top_k & planted) / k if k else 0.0,
        "filter_recall": len(passed & planted) / k if k else 0.0,
        "min_planted": min(scores[p] for p in planted) if planted else 0.0,
        "max_other": max(others) if others else 0.0,
    }


def bench_documents(doc_counts: list[int], settings: AnalysisSettings, budget: float,
                    repeats: int, seed: int
                    ) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Experiment 1. Returns (timing rows, accuracy rows, score rows, sweep rows).

    Score rows and the threshold sweep are for the largest d only.
    """
    rows: list[dict] = []
    accuracy: list[dict] = []
    score_rows: list[dict] = []
    sweep: list[dict] = []
    w, n = settings.phrase_length, settings.ngram_size

    # 1. Build every batch and plan every measurement (pilot runs decide
    #    which methods must be sampled).
    jobs: dict[tuple[int, str], Job] = {}
    batches: dict[int, tuple[Any, list[Document], AnalysisResult]] = {}
    log("Preparing batches and planning measurements...")
    for d in doc_counts:
        dataset = generate_dataset(d, seed=seed + d)
        docs = prepare_all(dataset.documents, settings)
        pairs = list(generate_pairs(d))
        toks = [doc.tokens for doc in docs]
        batches[d] = (dataset, docs, run_optimized(docs, settings))
        jobs[(d, "preprocessing")] = call_job(lambda texts=dataset.documents: prepare_all(texts, settings))
        jobs[(d, "naive")] = pair_job(
            lambda i, j, t=toks: naive_common_phrases(t[i], t[j], w), pairs, budget, d)
        jobs[(d, "rabin_karp")] = pair_job(
            lambda i, j, t=toks: find_shared_phrases(t[i], t[j], w), pairs, budget, d)
        jobs[(d, "ngram")] = call_job(
            lambda t=toks: ngram_filter(build_fingerprints(t, n), settings.filter_threshold,
                                        _min_windows(n)))
        jobs[(d, "lcs")] = pair_job(
            lambda i, j, t=toks: lcs_length_optimized(t[i], t[j]), pairs, budget, d)
        jobs[(d, "pipeline_no_filter")] = unfiltered_pipeline_job(docs, pairs, settings, budget, d)
        jobs[(d, "pipeline_filter")] = call_job(lambda docs=docs: run_optimized(docs, settings))
        sampled = [m for (dd, m), job in jobs.items() if dd == d and job.estimated]
        log(f"  d={d:<4} {len(pairs):>6,} pairs, {len(dataset.planted):>2} planted, avg "
            f"{statistics.fmean(len(t) for t in toks):.0f} words; sampled: {', '.join(sampled) or 'none'}")

    # 2. Measure, interleaving the rounds.
    log(f"Timing {len(jobs)} measurements x {repeats} rounds...")
    runs = run_rounds(jobs, repeats, "documents")

    # 3. Collect results.
    for d in doc_counts:
        dataset, docs, analysis = batches[d]
        k = d * (d - 1) // 2
        log(f"\n[d={d}] {k:,} pairs")
        for method in ["preprocessing"] + METHODS:
            job, values = jobs[(d, method)], runs[(d, method)]
            seconds = statistics.fmean(values)
            rows.append({"docs": d, "pairs": k, "method": method, "seconds": seconds,
                         "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                         "estimated": job.estimated, "sampled_pairs": job.sampled,
                         "candidates": analysis.stats["candidates"] if method == "pipeline_filter" else ""})
            mark = f" (est. from {job.sampled} pairs)" if job.estimated else ""
            log(f"  {method:<20} {seconds:10.3f} s{mark}")

        acc = evaluate_accuracy(analysis, dataset.planted)
        accuracy.append({"docs": d, "pairs": k, "planted": len(dataset.planted),
                         "candidates": analysis.stats["candidates"], **acc})
        log(f"  accuracy: precision {acc['precision']:.2f}  recall {acc['recall']:.2f}  "
            f"F1 {acc['f1']:.2f}  precision@k {acc['precision_at_k']:.2f}  "
            f"filter recall {acc['filter_recall']:.2f}")

        if d == max(doc_counts):
            for p in analysis.pairs:
                score_rows.append({"doc_a": p.a_id, "doc_b": p.b_id, "final": p.scores.combined,
                                   "planted": (p.a_id, p.b_id) in dataset.planted,
                                   "filtered": p.filtered})
            for step in range(1, 20):
                sweep.append(evaluate_accuracy(analysis, dataset.planted, step / 20))
    return rows, accuracy, score_rows, sweep


# ============================================================================
# Experiment 2: document length
# ============================================================================

def make_pair(length: int, seed: int) -> tuple[list[str], list[str]]:
    """A source document and a lightly disguised full copy, both exactly
    `length` words after preprocessing."""
    rng = random.Random(seed)
    params = CopyParams(copy_fraction=1.0, insert_rate=0.03, delete_rate=0.03, synonym_rate=0.2)
    words = int(length * 1.8)
    while True:
        sentences = generate_sentences(words, rng)
        a = preprocess(sentences_to_text(sentences))[0]
        b = preprocess(sentences_to_text(make_plagiarised_copy(sentences, params, rng)))[0]
        if len(a) >= length and len(b) >= length:
            return a[:length], b[:length]
        words = int(words * 1.3)


def loglog_slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of log(y) against log(x): the empirical exponent."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = statistics.fmean(lx), statistics.fmean(ly)
    var = sum((x - mx) ** 2 for x in lx)
    return sum((x - mx) * (y - my) for x, y in zip(lx, ly)) / var if var else float("nan")


def bench_lengths(lengths: list[int], settings: AnalysisSettings, repeats: int, seed: int
                  ) -> tuple[list[dict], dict[str, float]]:
    """Experiment 2. Returns (timing rows, fitted slope per method)."""
    w, n = settings.phrase_length, settings.ngram_size
    rows: list[dict] = []
    log("\n[single pair, growing length]")
    jobs: dict[tuple[int, str], Job] = {}
    for length in lengths:
        a, b = make_pair(length, seed + length)
        jobs[(length, "naive")] = call_job(lambda a=a, b=b: naive_common_phrases(a, b, w))
        jobs[(length, "rabin_karp")] = call_job(lambda a=a, b=b: find_shared_phrases(a, b, w))
        jobs[(length, "ngram")] = call_job(
            lambda a=a, b=b: containment_similarity(build_fingerprint(a, n), build_fingerprint(b, n)))
        jobs[(length, "lcs")] = call_job(lambda a=a, b=b: lcs_length_optimized(a, b))
    runs = run_rounds(jobs, repeats, "length")

    for length in lengths:
        line = []
        for method in PAIR_METHODS:
            values = runs[(length, method)]
            seconds = statistics.fmean(values)
            rows.append({"length": length, "method": method, "seconds": seconds,
                         "stdev": statistics.stdev(values) if len(values) > 1 else 0.0})
            line.append(f"{method} {seconds * 1000:9.2f} ms")
        log(f"  L={length:5}  " + "  ".join(line))

    slopes = {}
    for method in PAIR_METHODS:
        points = [(r["length"], r["seconds"]) for r in rows
                  if r["method"] == method and r["length"] >= SLOPE_MIN_LENGTH and r["seconds"] > 0]
        slopes[method] = loglog_slope([p[0] for p in points], [p[1] for p in points]) \
            if len(points) >= 2 else float("nan")
    log("  log-log slopes: " + ", ".join(f"{m} {s:.2f}" for m, s in slopes.items()))
    return rows, slopes


# ============================================================================
# Output
# ============================================================================

def save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write rows as CSV with a header from the first row's keys."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def write_summary(path: Path, doc_rows: list[dict], accuracy: list[dict],
                  slopes: dict[str, float], settings: AnalysisSettings, args: argparse.Namespace) -> None:
    """Plain-text summary of the key numbers, for the report."""
    lines = ["Benchmark summary", "=================", "",
             f"Settings: n-gram {settings.ngram_size}, phrase length {settings.phrase_length}, "
             f"filter threshold {settings.filter_threshold}, suspicious threshold "
             f"{settings.suspicious_threshold}, {args.repeats} runs averaged, budget {args.budget} s", ""]
    if doc_rows:
        lines += ["Runtime over all pairs (seconds; * = estimated from a sample of pairs)", ""]
        header = f"{'docs':>5} {'pairs':>7} " + " ".join(f"{m:>19}" for m in ["preprocessing"] + METHODS)
        lines.append(header)
        for d in sorted({r["docs"] for r in doc_rows}):
            by_method = {r["method"]: r for r in doc_rows if r["docs"] == d}
            cells = []
            for m in ["preprocessing"] + METHODS:
                r = by_method[m]
                cells.append(f"{r['seconds']:>18.3f}{'*' if r['estimated'] else ' '}")
            lines.append(f"{d:>5} {by_method['naive']['pairs']:>7} " + " ".join(cells))
        lines.append("")
        lines += ["Filter speed-up (pipeline without filter / with filter)", ""]
        for d in sorted({r["docs"] for r in doc_rows}):
            by_method = {r["method"]: r for r in doc_rows if r["docs"] == d}
            ratio = by_method["pipeline_no_filter"]["seconds"] / by_method["pipeline_filter"]["seconds"]
            lines.append(f"  d={d:>3}: x{ratio:,.0f}  ({by_method['pipeline_filter']['candidates']} of "
                         f"{by_method['pipeline_filter']['pairs']:,} pairs passed the filter)")
        lines.append("")
    if accuracy:
        lines += ["Detection of planted pairs", ""]
        lines.append(f"{'docs':>5} {'planted':>8} {'precision':>10} {'recall':>8} {'F1':>6} "
                     f"{'P@k':>6} {'filter recall':>14}")
        for a in accuracy:
            lines.append(f"{a['docs']:>5} {a['planted']:>8} {a['precision']:>10.2f} {a['recall']:>8.2f} "
                         f"{a['f1']:>6.2f} {a['precision_at_k']:>6.2f} {a['filter_recall']:>14.2f}")
        lines.append("")
    if slopes:
        lines += [f"Log-log slope of time vs length (lengths >= {SLOPE_MIN_LENGTH}; "
                  "about 1 = linear, about 2 = quadratic)", ""]
        lines += [f"  {m:<11} {s:.2f}" for m, s in slopes.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Similarity checker benchmarks")
    parser.add_argument("--quick", action="store_true", help="small sizes for a fast check")
    parser.add_argument("--docs", type=int, nargs="+", help="document counts (experiment 1)")
    parser.add_argument("--lengths", type=int, nargs="+", help="pair lengths (experiment 2)")
    parser.add_argument("--repeats", type=int, default=3, help="runs to average (default 3)")
    parser.add_argument("--budget", type=float, default=None,
                        help="seconds per full run before sampling pairs (default 5, quick 1)")
    parser.add_argument("--only", choices=["documents", "length"], help="run one experiment")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--out", default=str(config.RESULTS_DIR))
    args = parser.parse_args(argv)
    args.docs = args.docs or (QUICK_DOC_COUNTS if args.quick else DEFAULT_DOC_COUNTS)
    args.lengths = args.lengths or (QUICK_LENGTHS if args.quick else DEFAULT_LENGTHS)
    args.budget = args.budget if args.budget is not None else (1.0 if args.quick else 5.0)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = AnalysisSettings()
    sys.setrecursionlimit(10_000)
    started = time.perf_counter()

    doc_rows: list[dict] = []
    accuracy: list[dict] = []
    slopes: dict[str, float] = {}
    if args.only in (None, "documents"):
        doc_rows, accuracy, score_rows, sweep = bench_documents(
            args.docs, settings, args.budget, args.repeats, args.seed)
        save_csv(doc_rows, out / "runtime_vs_documents.csv")
        save_csv(accuracy, out / "accuracy.csv")
        save_csv(score_rows, out / "scores_largest_batch.csv")
        save_csv(sweep, out / "threshold_sweep.csv")
        plots.plot_runtime_vs_documents(doc_rows, out / "runtime_vs_documents.png")
        plots.plot_filter_effect(doc_rows, out / "filter_effect.png")
        plots.plot_accuracy(accuracy, out / "accuracy_vs_documents.png")
        plots.plot_threshold_sweep(sweep, settings.suspicious_threshold, out / "threshold_sweep.png")
        plots.plot_score_distribution(score_rows, settings.suspicious_threshold,
                                      out / "score_distribution.png")
    if args.only in (None, "length"):
        length_rows, slopes = bench_lengths(args.lengths, settings, args.repeats, args.seed)
        save_csv(length_rows, out / "runtime_vs_length.csv")
        plots.plot_runtime_vs_length(length_rows, slopes, out / "runtime_vs_length.png")

    write_summary(out / "summary.txt", doc_rows, accuracy, slopes, settings, args)
    log(f"\nDone in {time.perf_counter() - started:.0f} s. CSV files, graphs and summary.txt "
        f"are in {out.resolve()}")


if __name__ == "__main__":
    main()

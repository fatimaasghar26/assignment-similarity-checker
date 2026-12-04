"""Accuracy on REAL student answers: the Clough & Stevenson plagiarism corpus.

    python -m benchmarks.evaluate_real <corpus folder> [--out results]

The corpus (Clough & Stevenson, "Developing a corpus of plagiarised short
answers", Language Resources and Evaluation 45(1), 2011) has 5 short
computer-science questions. For each there is a Wikipedia source article and
19 student answers, labelled by how they were written:
    cut    copied from the source        light  lightly revised copy
    heavy  heavily revised copy          non    written independently
The folder needs the 100 .txt files and file_information.csv. They are not
included in this repository; mirrors exist on GitHub.

Each question is analysed as one class (source + 19 answers) with the real
pipeline. A (source, answer) pair is "copied" when the answer is cut, light
or heavy, "independent" when it is non. Two answers labelled cut that were
copied from a DIFFERENT article than the corpus source (g2pE_taskc,
g4pD_taskb) are left out: no checker can link them to a source it was not
given.

Writes <out>/real_corpus_pairs.csv and <out>/real_corpus_summary.txt.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

import config
from models import AnalysisSettings
from pipeline import prepare_batch, run_optimized
from preprocessing.extractors import extract_txt

WRONG_SOURCE = {"g2pE_taskc", "g4pD_taskb"}
CATEGORIES = ["cut", "light", "heavy", "non"]


def load_labels(folder: Path) -> dict[str, tuple[str, str]]:
    with open(folder / "file_information.csv", encoding="utf-8") as fh:
        return {r["File"].removesuffix(".txt"): (r["Task"], r["Category"]) for r in csv.DictReader(fh)}


def source_pairs(folder: Path, settings: AnalysisSettings) -> tuple[list[dict], float]:
    """Score every (source, answer) pair, one class per question.

    Returns:
        (rows, highest score of two different students' answers where at
        least one wrote independently): the false alarm the threshold must
        stay above, since a class usually has no source file uploaded.
    """
    labels = load_labels(folder)
    rows = []
    student_max = 0.0
    for task in "abcde":
        names = [f"orig_task{task}"] + sorted(n for n, (t, c) in labels.items()
                                              if t == task and c != "orig")
        texts = [(n, extract_txt((folder / f"{n}.txt").read_bytes())) for n in names]
        docs, _ = prepare_batch(texts, settings)
        for p in run_optimized(docs, settings).pairs:
            a, b = names[p.a_id], names[p.b_id]
            if not a.startswith("orig") and not b.startswith("orig"):
                if "non" in (labels[a][1], labels[b][1]):
                    student_max = max(student_max, p.scores.combined)
                continue
            student = b if a.startswith("orig") else a
            if student in WRONG_SOURCE:
                continue
            s = p.scores
            rows.append({"task": task, "answer": student, "category": labels[student][1],
                         "ngram": s.jaccard, "rabin_karp": s.rabin_karp, "lcs": s.lcs,
                         "final": s.combined, "passed_filter": not p.filtered,
                         "flagged": p.suspicious})
    return rows, student_max


def summarise(rows: list[dict], settings: AnalysisSettings, student_max: float) -> list[str]:
    copied = [r for r in rows if r["category"] != "non"]
    independent = [r for r in rows if r["category"] == "non"]
    lines = ["Accuracy on real student answers (Clough & Stevenson corpus)",
             "=" * 61, "",
             f"Settings: suspicious threshold {settings.suspicious_threshold}, filter "
             f"{settings.filter_threshold}, n-gram {settings.ngram_size}, phrase "
             f"{settings.phrase_length}, weights {settings.weights}", "",
             f"{len(copied)} copied and {len(independent)} independent (source, answer) pairs", "",
             f"{'category':<8} {'n':>3} {'final mean':>10} {'min':>6} {'max':>6} "
             f"{'passed filter':>14} {'flagged':>8}"]
    for cat in CATEGORIES:
        rs = [r for r in rows if r["category"] == cat]
        fin = [r["final"] for r in rs]
        lines.append(f"{cat:<8} {len(rs):>3} {st.fmean(fin):>10.2f} {min(fin):>6.2f} {max(fin):>6.2f} "
                     f"{sum(r['passed_filter'] for r in rs):>10}/{len(rs):<3} "
                     f"{sum(r['flagged'] for r in rs):>4}/{len(rs)}")
    pos = [r["final"] for r in copied]
    neg = [r["final"] for r in independent]
    auc = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    tp = sum(r["flagged"] for r in copied)
    fp = sum(r["flagged"] for r in independent)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / len(copied)
    lines += ["",
              f"Flagged at the default threshold: precision {precision:.2f}, recall {recall:.2f} "
              f"({tp} of {len(copied)} copies, {fp} independent answers flagged)",
              f"Ranking quality (AUC: chance a copy outscores an independent answer): {auc:.3f}",
              f"Highest independent answer vs the source: {max(neg):.3f}",
              f"Highest pair of two students where at least one wrote independently: {student_max:.3f}",
              "  (the false alarm the threshold must stay above when no source is uploaded,",
              "   which is the usual case in a class; hence the default 0.30, not 0.10)", "",
              "Threshold sweep (source vs answer):"]
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        tp_t = sum(p >= t for p in pos)
        fp_t = sum(n >= t for n in neg)
        p_t = tp_t / (tp_t + fp_t) if tp_t + fp_t else 1.0
        lines.append(f"  {t:.2f}: precision {p_t:.2f}  recall {tp_t / len(pos):.2f}  "
                     f"false alarms {fp_t}")
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path, help="folder with the corpus .txt files and file_information.csv")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args(argv)
    settings = AnalysisSettings()
    rows, student_max = source_pairs(args.corpus, settings)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "real_corpus_pairs.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    text = "\n".join(summarise(rows, settings, student_max)) + "\n"
    (args.out / "real_corpus_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

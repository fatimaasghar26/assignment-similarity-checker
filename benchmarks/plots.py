"""matplotlib graphs for the report (PNG files in results/).

Colours follow a fixed categorical order, and each method keeps its colour in
every graph. Markers differ per series too, so the lines can be told apart
in greyscale print or by colour-blind readers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")          # render to files, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]

METHOD_ORDER = ["naive", "rabin_karp", "ngram", "lcs", "pipeline_no_filter", "pipeline_filter"]
METHOD_LABELS = {
    "naive": "Naive matching",
    "rabin_karp": "Rabin-Karp",
    "ngram": "N-gram Jaccard",
    "lcs": "LCS (DP)",
    "pipeline_no_filter": "Pipeline, no filter",
    "pipeline_filter": "Pipeline, with filter",
}
STYLE = {m: (CATEGORICAL[i], MARKERS[i]) for i, m in enumerate(METHOD_ORDER)}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 10.5, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "legend.frameon": False, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 2, "lines.markersize": 6,
})


def _seconds_label(value: float, _pos: Any = None) -> str:
    if value >= 1:
        return f"{value:,.0f} s"
    if value >= 1e-3:
        return f"{value * 1e3:g} ms"
    return f"{value * 1e6:g} µs"


def _log_seconds_axis(ax) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(_seconds_label))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.grid(True, which="major")
    ax.grid(False, which="minor")


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=9.5, color=TEXT_2, va="bottom")


def _end_label(ax, x: float, y: float, text: str) -> None:
    ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=9, color=TEXT_2)


def _end_labels(ax, x: float, items: list[tuple[float, str]], min_gap: float = 0.05) -> None:
    """Direct labels at the right end of several lines on a linear 0..1 axis.

    Labels whose values are closer than min_gap are merged into one
    ("Precision, Precision@k") instead of being drawn on top of each other.
    """
    groups: list[list[tuple[float, str]]] = []
    for y, text in sorted(items):
        if groups and y - groups[-1][-1][0] < min_gap:
            groups[-1].append((y, text))
        else:
            groups.append([(y, text)])
    for group in groups:
        y = sum(v for v, _ in group) / len(group)
        _end_label(ax, x, y, ", ".join(t for _, t in group))


def _save(fig, path: str | Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _series(rows: list[dict], method: str, x_key: str) -> list[dict]:
    return sorted((r for r in rows if r["method"] == method), key=lambda r: r[x_key])


def _plot_method(ax, rows: list[dict], method: str, x_key: str, label: str | None = None) -> None:
    """Line for one method; estimated points get hollow markers."""
    data = _series(rows, method, x_key)
    if not data:
        return
    colour, marker = STYLE[method]
    xs = [r[x_key] for r in data]
    ys = [r["seconds"] for r in data]
    ax.plot(xs, ys, color=colour, marker=marker, label=label or METHOD_LABELS[method],
            markeredgecolor=colour, markerfacecolor=colour, zorder=3)
    hollow = [(x, y) for x, y, r in zip(xs, ys, data) if r.get("estimated") in (True, "True")]
    if hollow:
        ax.plot([p[0] for p in hollow], [p[1] for p in hollow], linestyle="none", marker=marker,
                markerfacecolor=SURFACE, markeredgecolor=colour, markeredgewidth=1.8, zorder=4)


# ---- experiment 1 ---------------------------------------------------------------

def plot_runtime_vs_documents(rows: list[dict], path: str | Path) -> None:
    """Runtime over all pairs vs number of documents, one line per method (log y)."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method in METHOD_ORDER:
        _plot_method(ax, rows, method, "docs")
    _log_seconds_axis(ax)
    ax.set_xlabel("Number of documents d   (pairs compared = d(d−1)/2)")
    ax.set_ylabel("Time for all pairs (log scale)")
    ax.set_title("Runtime vs number of documents", pad=26)
    _subtitle(ax, "Mean of 3 runs, 300–800 words per document. "
                  "Hollow markers: extrapolated from a random sample of pairs.")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(fig, path)


def plot_filter_effect(rows: list[dict], path: str | Path) -> None:
    """Pipeline with vs without the n-gram filter: runtime and speed-up."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    for method in ("pipeline_no_filter", "pipeline_filter"):
        _plot_method(left, rows, method, "docs")
    _log_seconds_axis(left)
    left.set_xlabel("Number of documents d")
    left.set_ylabel("Time for the whole batch (log scale)")
    left.set_title("Full pipeline runtime", pad=24)
    _subtitle(left, "Hollow markers: extrapolated from a sample of pairs.")
    left.legend(loc="center right")
    left.set_xlim(0, max(r["docs"] for r in rows) * 1.05)

    docs = sorted({r["docs"] for r in rows})
    with_filter = {r["docs"]: r for r in _series(rows, "pipeline_filter", "docs")}
    without = {r["docs"]: r for r in _series(rows, "pipeline_no_filter", "docs")}
    ratios = [without[d]["seconds"] / with_filter[d]["seconds"] for d in docs]
    positions = range(len(docs))
    right.bar(positions, ratios, color=STYLE["pipeline_filter"][0], width=0.6, zorder=3)
    for x, ratio, d in zip(positions, ratios, docs):
        right.annotate(f"×{ratio:,.0f}", (x, ratio), xytext=(0, 4), textcoords="offset points",
                       ha="center", fontsize=9, color=TEXT)
    right.set_xticks(list(positions), [str(d) for d in docs])
    right.set_xlabel("Number of documents d")
    right.set_ylabel("Times faster with the filter")
    right.set_title("Speed-up from the n-gram filter", pad=24)
    kept = ", ".join(f"{with_filter[d]['candidates']}/{with_filter[d]['pairs']:,}" for d in docs[-2:])
    _subtitle(right, f"Pairs that reach LCS (largest batches): {kept}")
    right.grid(axis="x", visible=False)
    right.set_ylim(0, max(ratios) * 1.15)
    fig.tight_layout()
    _save(fig, path)


def plot_accuracy(rows: list[dict], path: str | Path) -> None:
    """Precision, recall, F1 and precision@k on the planted pairs vs d."""
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 score"),
               ("precision_at_k", "Precision@k (top-k ranked)")]
    fig, ax = plt.subplots(figsize=(9, 5))
    docs = [r["docs"] for r in rows]
    ends = []
    for i, (key, label) in enumerate(metrics):
        values = [r[key] for r in rows]
        # Precision@k drawn dashed and on top, so an identical precision line shows through.
        dashed = key == "precision_at_k"
        ax.plot(docs, values, color=CATEGORICAL[i], marker=MARKERS[i], label=label,
                linestyle="--" if dashed else "-", zorder=4 if dashed else 3)
        ends.append((values[-1], label.split(" (")[0]))
    _end_labels(ax, docs[-1], ends)
    threshold = rows[0]["threshold"] if rows else 0
    ax.set_ylim(-0.02, 1.08)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Number of documents d")
    ax.set_ylabel("Score")
    ax.set_title("Detection of planted plagiarised pairs", pad=26)
    _subtitle(ax, f"Flagged = final score ≥ {threshold:.0%}. Precision@k: share of the top-k "
                  "ranked pairs that are planted (k = number planted).")
    ax.legend(loc="lower left")
    ax.set_xlim(0, docs[-1] * 1.18)
    _save(fig, path)


def plot_threshold_sweep(rows: list[dict], current: float, path: str | Path) -> None:
    """Precision / recall / F1 as the suspicious threshold changes (largest batch)."""
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = [r["threshold"] for r in rows]
    ends = []
    for i, (key, label) in enumerate([("precision", "Precision"), ("recall", "Recall"),
                                      ("f1", "F1 score")]):
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color=CATEGORICAL[i], marker=MARKERS[i], label=label, zorder=3)
        ends.append((ys[-1], label))
    _end_labels(ax, xs[-1], ends)
    # Among equally good thresholds, quote the highest (fewest false alarms on real data).
    best_f1 = max(r["f1"] for r in rows)
    best = max((r for r in rows if r["f1"] == best_f1), key=lambda r: r["threshold"])
    ax.axvline(current, color=TEXT_2, linestyle="--", linewidth=1.2)
    ax.annotate(f"current threshold {current:.0%}", (current, 0.04), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=TEXT_2)
    ax.annotate(f"best F1 {best['f1']:.2f} at {best['threshold']:.0%}",
                (best["threshold"], best["f1"]), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=9, color=TEXT)
    ax.set_ylim(-0.02, 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Suspicious threshold on the final score")
    ax.set_ylabel("Score")
    ax.set_title("Choosing the suspicious threshold", pad=26)
    _subtitle(ax, "Largest batch. Higher threshold: fewer false alarms, more missed copies.")
    ax.legend(loc="lower left")
    ax.margins(x=0.12)
    _save(fig, path)


def plot_score_distribution(rows: list[dict], threshold: float, path: str | Path) -> None:
    """Histogram of final scores: planted pairs vs all other pairs (log counts)."""
    if not rows:
        return
    planted = [r["final"] for r in rows if r["planted"]]
    others = [r["final"] for r in rows if not r["planted"]]
    bins = [i / 50 for i in range(51)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(others, bins=bins, color=CATEGORICAL[0], label=f"Other pairs ({len(others):,})",
            edgecolor=SURFACE, linewidth=1, zorder=3)
    ax.hist(planted, bins=bins, color=CATEGORICAL[1], label=f"Planted copies ({len(planted)})",
            edgecolor=SURFACE, linewidth=1, zorder=4)
    ax.axvline(threshold, color=TEXT_2, linestyle="--", linewidth=1.2)
    ax.annotate(f"threshold {threshold:.0%}", (threshold, 1), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=TEXT_2,
                xycoords=("data", "axes fraction"), va="top")
    ax.set_yscale("log")
    ax.set_ylim(0.8, None)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Final similarity score")
    ax.set_ylabel("Number of pairs (log scale)")
    ax.set_title("How well the final score separates copies", pad=26)
    _subtitle(ax, f"Largest batch, all {len(rows):,} pairs.")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


# ---- experiment 2 ---------------------------------------------------------------

def plot_runtime_vs_length(rows: list[dict], slopes: dict[str, float], path: str | Path) -> None:
    """One pair, growing length, log-log axes; legend shows the fitted slopes."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in rows)]
    for method in methods:
        slope = slopes.get(method, float("nan"))
        _plot_method(ax, rows, method, "length",
                     label=f"{METHOD_LABELS[method]}   (slope {slope:.2f})")
    lengths = sorted({r["length"] for r in rows})

    # Faint guides through the last point: slope 1 = O(n + m), slope 2 = O(n * m).
    for method, power, text in (("naive", 2, "∝ n²"), ("rabin_karp", 1, "∝ n")):
        data = _series(rows, method, "length")
        if not data:
            continue
        x_end, y_end = data[-1]["length"], data[-1]["seconds"]
        guide = [y_end * (x / x_end) ** power for x in lengths]
        ax.plot(lengths, guide, color=TEXT_2, linestyle=":", linewidth=1.2, zorder=2)
        ax.annotate(text, (lengths[0], guide[0]), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9, color=TEXT_2)

    ax.set_xscale("log")
    ax.set_xticks(lengths, [f"{x:,}" for x in lengths])
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    _log_seconds_axis(ax)
    ax.set_xlabel("Words per document, n = m (log scale)")
    ax.set_ylabel("Time for one pair (log scale)")
    ax.set_title("Growth with document length: O(n·m) vs O(n+m)", pad=26)
    _subtitle(ax, "One plagiarised pair, mean of 3 runs. On log-log axes the slope is the exponent; "
                  "dotted guides show slope 1 and 2.")
    ax.legend(loc="upper left")
    ax.margins(x=0.08)
    _save(fig, path)

"""Timing helpers.

Clock: time.process_time, the CPU time used by this process. Unlike wall-clock
time (perf_counter) it does not count time when other programs use the CPU or
when the computer sleeps, both of which distorted unattended runs on a
laptop by up to 100x. The benchmarks are single-threaded, so CPU time equals
the time the algorithm itself needs. Windows updates CPU time only about
every 15 ms, so each measurement repeats the work until it lasts at least
MIN_MEASURE seconds and divides by the number of repetitions (as timeit does).

Slow methods (naive matching, LCS on every pair) would take hours at d = 200
in pure Python, so time_pairwise times a random sample of pairs and scales
the result up when timing every pair would exceed a time budget. Such
results are marked estimated=True and drawn hollow in the graphs.
"""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

CLOCK = time.process_time
MIN_MEASURE = 0.2       # seconds; well above the ~15 ms clock resolution on Windows


def measure(fn: Callable[[], Any]) -> float:
    """CPU seconds for one call of fn, repeating the call until the total
    reaches MIN_MEASURE (a slow fn runs once)."""
    calls = 0
    start = CLOCK()
    while True:
        fn()
        calls += 1
        elapsed = CLOCK() - start
        if elapsed >= MIN_MEASURE:
            return elapsed / calls


@dataclass
class Timing:
    """Mean of repeated runs, in seconds."""

    seconds: float
    runs: list[float]
    estimated: bool = False     # True if scaled up from a sample of pairs
    sampled: int = 0            # pairs actually timed (0 = all)

    @property
    def stdev(self) -> float:
        return statistics.stdev(self.runs) if len(self.runs) > 1 else 0.0


def time_call(fn: Callable[..., Any], *args: Any, repeats: int = 3, **kwargs: Any) -> Timing:
    """Measure fn(*args, **kwargs) `repeats` times and return the mean."""
    runs = [measure(lambda: fn(*args, **kwargs)) for _ in range(repeats)]
    return Timing(seconds=statistics.fmean(runs), runs=runs)


def _run_pairs(fn: Callable[[int, int], Any], pairs: Sequence[tuple[int, int]]) -> float:
    """CPU seconds for one pass of fn over the pairs."""
    def one_pass() -> None:
        for i, j in pairs:
            fn(i, j)
    return measure(one_pass)


def warm_up(seconds: float = 1.0) -> None:
    """Busy-loop briefly so the CPU leaves its power-saving clock speed
    before a measurement (otherwise the first timings come out slow)."""
    end = time.perf_counter() + seconds
    x = 0
    while time.perf_counter() < end:
        x += 1


@dataclass
class PairPlan:
    """Which pairs to time and how to scale the result to all pairs."""

    pairs: list[tuple[int, int]]
    scale: float             # total pairs / timed pairs
    estimated: bool

    @property
    def sampled(self) -> int:
        return len(self.pairs) if self.estimated else 0


def plan_pairs(fn: Callable[[int, int], Any], pairs: Sequence[tuple[int, int]],
               budget: float, pilot_size: int = 20, min_sample: int = 150,
               seed: int = 0) -> PairPlan:
    """Decide (with a short pilot run) whether to time all pairs or a sample.

    Same rules as time_pairwise; used when the repeats of many measurements
    are interleaved, so every repeat times the same pairs.
    """
    order = list(pairs)
    random.Random(seed).shuffle(order)
    if not order:
        return PairPlan([], 1.0, False)
    per_pair = _run_pairs(fn, order[:pilot_size]) / len(order[:pilot_size])
    if per_pair * len(order) <= budget:
        return PairPlan(list(pairs), 1.0, False)
    size = min(len(order), max(min_sample, int(budget / per_pair)))
    if size == len(order):
        return PairPlan(list(pairs), 1.0, False)
    return PairPlan(order[:size], len(order) / size, True)


def time_plan(fn: Callable[[int, int], Any], plan: PairPlan) -> float:
    """One timed pass over the plan's pairs, scaled to all pairs (CPU seconds)."""
    return _run_pairs(fn, plan.pairs) * plan.scale if plan.pairs else 0.0


def time_pairwise(fn: Callable[[int, int], Any], pairs: Sequence[tuple[int, int]],
                  budget: float, repeats: int = 3, pilot_size: int = 20,
                  min_sample: int = 150, seed: int = 0) -> Timing:
    """Time fn(i, j) over every pair, or estimate it from a sample.

    The pairs are shuffled once with `seed` and every sample is a prefix of
    that order, so methods timed with the same seed run on the same pairs
    and their estimates are directly comparable.

    1. Pilot: time the first pilot_size pairs once -> time per pair.
    2. If per_pair * len(pairs) <= budget, time all pairs `repeats` times.
    3. Otherwise time the first max(min_sample, budget / per_pair) pairs
       `repeats` times and scale each run by len(pairs) / sample size.
       Documents differ in length, so a sample that is too small can land on
       unusually long or short pairs; min_sample keeps the estimate stable.

    Args:
        fn: Work for one pair, called as fn(i, j).
        pairs: All (i, j) pairs of the experiment.
        budget: Seconds one full repeat may take before sampling kicks in.
        repeats: Runs to average.
        pilot_size: Pairs used to predict the cost.
        min_sample: Smallest sample used for an estimate.
        seed: Seed for the shuffle (results are reproducible).

    Returns:
        Timing of one pass over all pairs (measured or estimated).
    """
    plan = plan_pairs(fn, pairs, budget, pilot_size, min_sample, seed)
    runs = [time_plan(fn, plan) for _ in range(repeats)]
    return Timing(seconds=statistics.fmean(runs), runs=runs,
                  estimated=plan.estimated, sampled=plan.sampled)

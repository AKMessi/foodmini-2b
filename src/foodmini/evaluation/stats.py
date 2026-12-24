"""Publication-grade statistical inference, baselines, and collapse diagnostics."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from statistics import median
from typing import Callable, Mapping, Sequence

from foodmini.evaluation.calibration import V2_MASS_BUCKETS, MassBucket, mass_to_bucket_index


@dataclass(frozen=True)
class BootstrapCI:
    point_estimate: float
    lower: float
    upper: float
    alpha: float
    n_resamples: int
    sample_size: int


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float] | None = None,
    *,
    stat_fn: Callable[[Sequence[float]], float] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 20260802,
) -> BootstrapCI:
    """Compute a percentile bootstrap CI for a metric or paired delta (A - B)."""
    if not values_a:
        raise ValueError("bootstrap requires at least one observation")
    if values_b is not None and len(values_b) != len(values_a):
        raise ValueError("paired bootstrap sequences must have equal length")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    fn = stat_fn or (lambda xs: sum(xs) / len(xs))
    n = len(values_a)
    if values_b is None:
        point = float(fn(values_a))
    else:
        point = float(fn(values_a) - fn(values_b))
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_a = [values_a[i] for i in indices]
        if values_b is None:
            draws.append(float(fn(sample_a)))
        else:
            sample_b = [values_b[i] for i in indices]
            draws.append(float(fn(sample_a) - fn(sample_b)))
    draws.sort()
    low_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    high_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return BootstrapCI(
        point_estimate=point,
        lower=draws[low_idx],
        upper=draws[high_idx],
        alpha=alpha,
        n_resamples=n_resamples,
        sample_size=n,
    )


def wilcoxon_signed_rank_pvalue(errors_a: Sequence[float], errors_b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value (exact for n<=20, tie-corrected normal for n>20)."""
    if len(errors_a) != len(errors_b):
        raise ValueError("sequences must have equal length")
    diffs = [float(a) - float(b) for a, b in zip(errors_a, errors_b, strict=True)]
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return 1.0
    indexed = sorted(enumerate(nonzero), key=lambda pair: abs(pair[1]))
    ranks = [0.0] * n
    i = 0
    tie_correction = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        tie_count = j - i + 1
        if tie_count > 1:
            tie_correction += tie_count * (tie_count * tie_count - 1)
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    w_plus = sum(rank for rank, d in zip(ranks, nonzero, strict=True) if d > 0)
    w_minus = sum(rank for rank, d in zip(ranks, nonzero, strict=True) if d < 0)
    w = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - tie_correction / 2.0) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w - mean_w) - 0.5) / math.sqrt(var_w)
    z = max(0.0, z)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def mcnemar_exact_pvalue(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """Exact two-sided McNemar binomial test on paired binary correctness vectors."""
    if len(correct_a) != len(correct_b):
        raise ValueError("sequences must have equal length")
    b = sum(int(bool(a) and not bool(c)) for a, c in zip(correct_a, correct_b, strict=True))
    c = sum(int(not bool(a) and bool(c)) for a, c in zip(correct_a, correct_b, strict=True))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def mode_collapse_diagnostics(
    masses_g: Sequence[float | int],
    *,
    buckets: tuple[MassBucket, ...] = V2_MASS_BUCKETS,
) -> dict[str, object]:
    """Quantify mass distribution spread and detect constant-value mode collapse."""
    if not masses_g:
        return {
            "count": 0,
            "unique_values": 0,
            "top_modes": [],
            "max_single_value_share": 0.0,
            "bucket_counts": {bucket.label: 0 for bucket in buckets},
            "bucket_entropy_bits": 0.0,
        }
    rounded = [round(float(m)) for m in masses_g]
    counts = Counter(rounded)
    total = len(rounded)
    top_modes = [(value, count, round(count / total, 4)) for value, count in counts.most_common(5)]
    bucket_counts = {bucket.label: 0 for bucket in buckets}
    for mass in masses_g:
        if mass < 0:
            continue
        idx = mass_to_bucket_index(mass, buckets=buckets)
        bucket_counts[buckets[idx].label] += 1
    entropy = 0.0
    for count in bucket_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    return {
        "count": total,
        "unique_values": len(counts),
        "top_modes": top_modes,
        "max_single_value_share": round(counts.most_common(1)[0][1] / total, 4),
        "bucket_counts": bucket_counts,
        "bucket_entropy_bits": round(entropy, 4),
    }


def constant_predictor_baselines(
    train_masses_g: Sequence[float],
    eval_pairs: Sequence[tuple[str, float]],
    *,
    train_by_name: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, float | None]:
    """Compute honest constant baselines on the exact matched evaluation subset."""
    if not train_masses_g or not eval_pairs:
        return {
            "global_mean_mae_g": None,
            "global_median_mae_g": None,
            "per_name_median_mae_g": None,
        }
    global_mean = sum(train_masses_g) / len(train_masses_g)
    global_med = float(median(train_masses_g))
    per_name_med = (
        {name: float(median(vals)) for name, vals in train_by_name.items() if vals}
        if train_by_name
        else {}
    )
    mean_err = [abs(global_mean - truth) for _, truth in eval_pairs]
    med_err = [abs(global_med - truth) for _, truth in eval_pairs]
    name_err = [abs(per_name_med.get(name, global_med) - truth) for name, truth in eval_pairs]
    return {
        "global_mean_mae_g": round(sum(mean_err) / len(mean_err), 4),
        "global_median_mae_g": round(sum(med_err) / len(med_err), 4),
        "per_name_median_mae_g": round(sum(name_err) / len(name_err), 4),
    }

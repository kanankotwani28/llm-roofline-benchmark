"""Descriptive statistics and nonparametric bootstrap.

Resampling unit = an independent benchmark *run* (or a paired experimental *block*), never the
individual tokens inside one run (tokens within a run share GPU state and are not independent).

Limitation (see docs/statistical_methods.md): with n = 7 runs a percentile bootstrap of the median
has poor coverage (the resampled median can only take values among 7 observed points, so the
interval is bounded by the sample range and tends to be too narrow/too discrete).  Treat the CIs
as descriptive uncertainty summaries, not guaranteed-coverage intervals.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

MAD_TO_SIGMA = 1.4826  # consistency constant for normally distributed data


def cv_pct(x: Sequence[float]) -> float:
    """Coefficient of variation: 100 * sample std (ddof=1) / mean.  Not the variance."""
    a = np.asarray(x, dtype=float)
    if a.size < 2:
        return float("nan")
    return 100.0 * float(a.std(ddof=1) / a.mean())


def robust_cv_pct(x: Sequence[float]) -> float:
    """100 * 1.4826 * MAD / median - a robust analogue of CV (outlier-insensitive)."""
    a = np.asarray(x, dtype=float)
    return 100.0 * MAD_TO_SIGMA * mad(a) / float(np.median(a)) if a.size else float("nan")


def mad(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    return float(np.median(np.abs(a - np.median(a))))


def iqr(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    return float(np.percentile(a, 75) - np.percentile(a, 25))


def describe(x: Sequence[float]) -> dict[str, float]:
    a = np.asarray(x, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std(ddof=1)) if a.size > 1 else float("nan"), "iqr": iqr(a), "mad": mad(a),
            "cv_pct": cv_pct(a), "robust_cv_pct": robust_cv_pct(a), "min": float(a.min()), "max": float(a.max())}


def percentile_latency(x: Sequence[float], min_samples: int = 20) -> dict[str, float | None]:
    """P50/P95/P99, reporting None for tail percentiles when the sample count cannot justify them
    (P95 needs >= 20 samples, P99 needs >= 100 for at least ~1 sample beyond the percentile)."""
    a = np.asarray(x, dtype=float)
    need = {"p50": 1, "p95": min_samples, "p99": max(5 * min_samples, 100)}
    return {k: (float(np.percentile(a, int(k[1:]))) if a.size >= n else None) for k, n in need.items()}


def bootstrap_ci(x: Sequence[float], stat: Callable[[np.ndarray], float] = np.median, n_boot: int = 10_000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI.  Returns (point_estimate, lo, hi)."""
    a = np.asarray(x, dtype=float)
    if a.size < 2:
        raise ValueError("need >= 2 observations")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    samples = a[idx]
    boots = np.median(samples, axis=1) if stat is np.median else np.apply_along_axis(stat, 1, samples)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(a)), float(lo), float(hi)


def paired_bootstrap_ci(baseline: Sequence[float], treatment: Sequence[float], n_boot: int = 10_000,
                        alpha: float = 0.05, seed: int = 0, ratio: bool = True) -> tuple[float, float, float]:
    """CI for the median paired improvement.  Pairs (block i) are resampled jointly.

    ratio=True  -> median(treatment_i / baseline_i)
    ratio=False -> median(treatment_i - baseline_i)
    """
    b, t = np.asarray(baseline, float), np.asarray(treatment, float)
    if b.shape != t.shape:
        raise ValueError("paired samples must have equal length (one pair per block)")
    d = t / b if ratio else t - b
    return bootstrap_ci(d, np.median, n_boot, alpha, seed)

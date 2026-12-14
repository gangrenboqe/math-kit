"""Descriptive statistics with single-pass, numerically stable algorithms."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return math.fsum(values) / len(values)


def variance(values: Sequence[float], ddof: int = 0) -> float:
    """Welford's online variance: stable even when the mean is huge.

    The naive sum(x^2) - n*mean^2 formula cancels catastrophically for data
    such as [1e9 + 1, 1e9 + 2, 1e9 + 3].
    """
    count = 0
    running_mean = 0.0
    m2 = 0.0
    for value in values:
        count += 1
        delta = float(value) - running_mean
        running_mean += delta / count
        m2 += delta * (float(value) - running_mean)
    if count - ddof <= 0:
        raise ValueError("not enough values for the requested ddof")
    return m2 / (count - ddof)


def std(values: Sequence[float], ddof: int = 0) -> float:
    return math.sqrt(variance(values, ddof=ddof))


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (the same definition as NumPy's default)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if not values:
        raise ValueError("quantile requires at least one value")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def median(values: Sequence[float]) -> float:
    return quantile(values, 0.5)


def covariance(xs: Sequence[float], ys: Sequence[float], ddof: int = 0) -> float:
    """Online covariance with the same stability argument as Welford's variance."""
    if len(xs) != len(ys):
        raise ValueError("covariance requires equal lengths")
    if not xs:
        raise ValueError("covariance requires at least one value")
    count = 0
    mean_x = 0.0
    mean_y = 0.0
    co_moment = 0.0
    for x, y in zip(xs, ys):
        count += 1
        delta_x = float(x) - mean_x
        mean_x += delta_x / count
        delta_y = float(y) - mean_y
        mean_y += delta_y / count
        co_moment += delta_x * (float(y) - mean_y)
    if count - ddof <= 0:
        raise ValueError("not enough values for the requested ddof")
    return co_moment / (count - ddof)


def zscore(values: Sequence[float], ddof: int = 0) -> List[float]:
    mu = mean(values)
    sigma = std(values, ddof=ddof)
    if sigma == 0.0:
        raise ValueError("zscore is undefined for zero variance")
    return [(float(value) - mu) / sigma for value in values]


def summary(values: Sequence[float]) -> Tuple[float, float, float]:
    """Return (mean, variance, std) in one pass over the data."""
    mu = mean(values)
    var = variance(values)
    return mu, var, math.sqrt(var)

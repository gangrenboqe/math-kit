"""Continuous distributions used as building blocks in tests and examples."""

from __future__ import annotations

import math

from .roots import bisection


def normal_pdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def normal_ppf(p: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Inverse CDF by bisection; useful for quantile-based risk checks."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    low = mu - 10.0 * sigma
    high = mu + 10.0 * sigma
    return bisection(lambda value: normal_cdf(value, mu, sigma) - p, low, high, tol=1e-12)

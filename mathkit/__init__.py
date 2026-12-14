"""mathkit: a tiny, dependency-free math toolbox with numerical stability as the goal."""

from .distributions import normal_cdf, normal_pdf, normal_ppf
from .linalg import det, dot, identity, matmul, solve, transpose
from .roots import bisection, newton, simpson, trapezoid
from .stability import hypot, kahan_sum, log_sum_exp, pairwise_sum, sigmoid, softmax
from .stats import covariance, mean, median, quantile, std, summary, variance, zscore

__all__ = [
    "bisection",
    "covariance",
    "det",
    "dot",
    "hypot",
    "identity",
    "kahan_sum",
    "log_sum_exp",
    "matmul",
    "mean",
    "median",
    "newton",
    "normal_cdf",
    "normal_pdf",
    "normal_ppf",
    "pairwise_sum",
    "quantile",
    "sigmoid",
    "simpson",
    "softmax",
    "solve",
    "std",
    "summary",
    "trapezoid",
    "transpose",
    "variance",
    "zscore",
]

__version__ = "0.1.0"

"""Numerically stable primitives, implemented with the Python standard library only."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence


def kahan_sum(values: Iterable[float]) -> float:
    """Compensated (Kahan) summation.

    A naive left-to-right sum loses low-order bits when the addends differ
    greatly in magnitude; the compensation term keeps them.
    """
    total = 0.0
    compensation = 0.0
    for value in values:
        y = float(value) - compensation
        t = total + y
        compensation = (t - total) - y
        total = t
    return total


def pairwise_sum(values: Sequence[float]) -> float:
    """Recursive pairwise summation: O(log n) error growth instead of O(n)."""
    if len(values) <= 8:
        return math.fsum(values)
    middle = len(values) // 2
    return pairwise_sum(values[:middle]) + pairwise_sum(values[middle:])


def log_sum_exp(values: Sequence[float]) -> float:
    """log(sum(exp(x))) without overflow for large inputs."""
    if not values:
        raise ValueError("log_sum_exp requires at least one value")
    largest = max(values)
    if largest == -math.inf:
        return -math.inf
    return largest + math.log(sum(math.exp(value - largest) for value in values))


def softmax(values: Sequence[float]) -> List[float]:
    """Softmax that cannot overflow for large logits and sums to 1."""
    if not values:
        raise ValueError("softmax requires at least one value")
    largest = max(values)
    exponentials = [math.exp(value - largest) for value in values]
    total = math.fsum(exponentials)
    return [value / total for value in exponentials]


def sigmoid(x: float) -> float:
    """Logistic function without exp overflow on large negative inputs."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def hypot(*values: float) -> float:
    """Euclidean norm without intermediate overflow/underflow."""
    return math.hypot(*values)

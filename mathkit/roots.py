"""Root finding and quadrature for smooth scalar functions."""

from __future__ import annotations

import math
from typing import Callable


def bisection(f: Callable[[float], float], a: float, b: float,
              tol: float = 1e-10, max_iter: int = 200) -> float:
    """Classic bisection: guaranteed to converge when f(a) and f(b) bracket a root."""
    fa = f(a)
    fb = f(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    for _ in range(max_iter):
        middle = 0.5 * (a + b)
        fm = f(middle)
        if abs(fm) < tol or 0.5 * (b - a) < tol:
            return middle
        if fa * fm < 0:
            b, fb = middle, fm
        else:
            a, fa = middle, fm
    return 0.5 * (a + b)


def newton(f: Callable[[float], float], df: Callable[[float], float], x0: float,
           tol: float = 1e-10, max_iter: int = 100) -> float:
    """Newton iteration with a tiny-step guard; raises when it cannot converge."""
    x = float(x0)
    for _ in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x
        slope = df(x)
        if slope == 0.0:
            raise ValueError("zero derivative; Newton iteration stalled")
        step = fx / slope
        x -= step
        if abs(step) < tol:
            return x
    raise ValueError("newton did not converge within max_iter")


def trapezoid(f: Callable[[float], float], a: float, b: float, n: int = 1000) -> float:
    if n <= 0:
        raise ValueError("n must be positive")
    h = (b - a) / n
    total = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        total += f(a + i * h)
    return total * h


def simpson(f: Callable[[float], float], a: float, b: float, n: int = 1000) -> float:
    """Composite Simpson rule; n is rounded up to the next even number."""
    if n <= 0:
        raise ValueError("n must be positive")
    if n % 2:
        n += 1
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += (4.0 if i % 2 else 2.0) * f(a + i * h)
    return total * h / 3.0

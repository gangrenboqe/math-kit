"""Small dense linear-algebra helpers (pure Python, no NumPy)."""

from __future__ import annotations

from typing import List, Sequence

Matrix = Sequence[Sequence[float]]


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    if len(u) != len(v):
        raise ValueError("dot requires equal lengths")
    return sum(float(a) * float(b) for a, b in zip(u, v))


def transpose(matrix: Matrix) -> List[List[float]]:
    if not matrix:
        return []
    return [[float(row[column]) for row in matrix] for column in range(len(matrix[0]))]


def matmul(left: Matrix, right: Matrix) -> List[List[float]]:
    if not left or not right:
        return []
    inner = len(right)
    if len(left[0]) != inner:
        raise ValueError("matmul shape mismatch")
    right_t = transpose(right)
    return [[dot(row, column) for column in right_t] for row in left]


def identity(n: int) -> List[List[float]]:
    if n < 0:
        raise ValueError("n must be non-negative")
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def solve(matrix: Matrix, rhs: Sequence[float]) -> List[float]:
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(matrix)
    if n == 0 or len(rhs) != n:
        raise ValueError("solve requires a square matrix and a matching rhs")
    if any(len(row) != n for row in matrix):
        raise ValueError("solve requires a square matrix")

    a = [[float(value) for value in row] for row in matrix]
    b = [float(value) for value in rhs]

    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(a[row][column]))
        if abs(a[pivot][column]) < 1e-15:
            raise ValueError("matrix is singular or numerically close to singular")
        if pivot != column:
            a[column], a[pivot] = a[pivot], a[column]
            b[column], b[pivot] = b[pivot], b[column]

        pivot_value = a[column][column]
        for row in range(column + 1, n):
            factor = a[row][column] / pivot_value
            if factor == 0.0:
                continue
            for k in range(column, n):
                a[row][k] -= factor * a[column][k]
            b[row] -= factor * b[column]

    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        residual = b[row] - sum(a[row][k] * x[k] for k in range(row + 1, n))
        x[row] = residual / a[row][row]
    return x


def det(matrix: Matrix) -> float:
    """Determinant from the same elimination, tracking row swaps."""
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("det requires a square matrix")
    a = [[float(value) for value in row] for row in matrix]
    sign = 1.0
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(a[row][column]))
        if abs(a[pivot][column]) < 1e-15:
            return 0.0
        if pivot != column:
            a[column], a[pivot] = a[pivot], a[column]
            sign = -sign
        for row in range(column + 1, n):
            factor = a[row][column] / a[column][column]
            for k in range(column, n):
                a[row][k] -= factor * a[column][k]
    result = sign
    for i in range(n):
        result *= a[i][i]
    return result

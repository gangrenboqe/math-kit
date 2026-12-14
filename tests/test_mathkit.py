import math

import pytest

import mathkit as mk


def test_kahan_sum_matches_fsum_for_tiny_addends():
    values = [1e16, 1.0, 1.0, 1.0]
    assert math.isclose(mk.kahan_sum(values), math.fsum(values), rel_tol=1e-15)


def test_pairwise_sum_matches_fsum():
    values = [0.1] * 1000
    assert math.isclose(mk.pairwise_sum(values), math.fsum(values), rel_tol=1e-15)


def test_log_sum_exp_does_not_overflow():
    assert math.isclose(mk.log_sum_exp([1000.0, 1000.0]), 1000.0 + math.log(2.0))


def test_log_sum_exp_all_negative_infinity():
    assert mk.log_sum_exp([-math.inf, -math.inf]) == -math.inf


def test_softmax_sums_to_one_even_with_large_logits():
    result = mk.softmax([1000.0, 1001.0, 999.0])
    assert math.isclose(sum(result), 1.0, rel_tol=1e-12)
    assert result[1] > result[0] > result[2]


def test_sigmoid_is_stable_for_extreme_inputs():
    assert mk.sigmoid(-1000.0) == 0.0
    assert mk.sigmoid(1000.0) == 1.0
    assert math.isclose(mk.sigmoid(0.0), 0.5)


def test_variance_is_stable_with_huge_offset():
    values = [1e9 + 1, 1e9 + 2, 1e9 + 3]
    assert math.isclose(mk.variance(values, ddof=1), 1.0, rel_tol=1e-12)


def test_variance_naive_formula_would_cancel():
    values = [1e9 + 1, 1e9 + 2, 1e9 + 3]
    naive = sum(v * v for v in values) / len(values) - mk.mean(values) ** 2
    assert abs(naive - 2.0 / 3.0) > 1e-3  # documents why Welford is needed


def test_quantile_matches_linear_interpolation():
    assert mk.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert mk.quantile([1, 2, 3, 4], 0.0) == 1.0
    assert mk.quantile([1, 2, 3, 4], 1.0) == 4.0
    assert math.isclose(mk.quantile([1, 2, 3, 4], 0.25), 1.75)


def test_median():
    assert mk.median([3, 1, 2]) == 2.0
    assert mk.median([4, 1, 3, 2]) == 2.5


def test_covariance_and_zscore():
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [2.0, 4.0, 6.0, 8.0]
    assert math.isclose(mk.covariance(xs, ys, ddof=1), 10.0 / 3.0)
    zs = mk.zscore(xs)
    assert math.isclose(mk.mean(zs), 0.0, abs_tol=1e-12)
    assert math.isclose(mk.std(zs), 1.0, rel_tol=1e-12)


def test_dot_matmul_transpose():
    assert mk.dot([1, 2, 3], [4, 5, 6]) == 32
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    assert mk.matmul(a, b) == [[19, 22], [43, 50]]
    assert mk.transpose(a) == [[1, 3], [2, 4]]


def test_solve_and_det():
    a = [[3.0, 2.0], [1.0, 4.0]]
    b = [7.0, 9.0]
    x = mk.solve(a, b)
    assert math.isclose(x[0], 1.0)
    assert math.isclose(x[1], 2.0)
    assert math.isclose(mk.det(a), 10.0)


def test_solve_rejects_singular_matrix():
    with pytest.raises(ValueError):
        mk.solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_bisection_and_newton_find_the_same_root():
    f = lambda x: x ** 3 - 2.0
    df = lambda x: 3.0 * x ** 2
    root_bisection = mk.bisection(f, 0.0, 2.0)
    root_newton = mk.newton(f, df, 1.0)
    assert math.isclose(root_bisection, 2.0 ** (1.0 / 3.0), rel_tol=1e-9)
    assert math.isclose(root_newton, root_bisection, rel_tol=1e-9)


def test_bisection_requires_a_bracket():
    with pytest.raises(ValueError):
        mk.bisection(lambda x: x * x + 1.0, -1.0, 1.0)


def test_quadrature_is_exact_for_cubic():
    f = lambda x: x ** 3 - 2 * x + 1
    exact = 0.25 * 2 ** 4 - 2 ** 2 + 2
    assert math.isclose(mk.simpson(f, 0.0, 2.0, n=4), exact, rel_tol=1e-12)
    assert math.isclose(mk.trapezoid(f, 0.0, 2.0, n=2000), exact, rel_tol=1e-6)


def test_simpson_uses_even_number_of_intervals():
    f = lambda x: x
    assert math.isclose(mk.simpson(f, 0.0, 1.0, n=3), 0.5, rel_tol=1e-12)


def test_normal_distribution_helpers():
    assert math.isclose(mk.normal_cdf(0.0), 0.5)
    assert math.isclose(mk.normal_pdf(0.0), 1.0 / math.sqrt(2.0 * math.pi))
    assert math.isclose(mk.normal_ppf(0.975), 1.959963984540054, rel_tol=1e-9)
    assert math.isclose(mk.normal_cdf(mk.normal_ppf(0.5)), 0.5, abs_tol=1e-12)


def test_summary_returns_consistent_triplet():
    mu, var, sigma = mk.summary([1.0, 2.0, 3.0])
    assert math.isclose(mu, 2.0)
    assert math.isclose(sigma, math.sqrt(var))


def test_empty_inputs_raise():
    for call in (
        lambda: mk.mean([]),
        lambda: mk.variance([]),
        lambda: mk.log_sum_exp([]),
        lambda: mk.softmax([]),
        lambda: mk.quantile([], 0.5),
    ):
        with pytest.raises(ValueError):
            call()

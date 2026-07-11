import numpy as np

from regimeopt.hmm.numerics import log_matrix, log_sum_exp, normalize_log


def test_log_sum_exp_matches_naive_computation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 7))
    naive = np.log(np.sum(np.exp(a), axis=1))
    result = log_sum_exp(a, axis=1)
    np.testing.assert_allclose(result, naive, rtol=1e-10)


def test_log_sum_exp_handles_values_that_overflow_in_naive_exp():
    # exp(1000) overflows to inf in float64; the naive np.log(sum(exp(a)))
    # would return inf here, which is exactly what log-space arithmetic
    # exists to avoid.
    a = np.array([1000.0, 1000.0, 1000.0])
    result = log_sum_exp(a)
    assert np.isfinite(result)
    np.testing.assert_allclose(result, 1000.0 + np.log(3), rtol=1e-10)


def test_log_sum_exp_ignores_neg_inf_entries():
    a = np.array([-np.inf, 0.0, -np.inf])
    result = log_sum_exp(a)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)


def test_log_sum_exp_all_neg_inf_row_is_neg_inf_not_nan():
    a = np.array([-np.inf, -np.inf])
    result = log_sum_exp(a)
    assert result == -np.inf


def test_normalize_log_exponentiates_to_a_probability_distribution():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(4, 3))
    normed = normalize_log(a, axis=1)
    sums = np.exp(normed).sum(axis=1)
    np.testing.assert_allclose(sums, 1.0, rtol=1e-10)


def test_log_matrix_maps_zero_to_very_negative_not_neg_inf_or_nan():
    m = np.array([0.0, 1.0, 0.5])
    result = log_matrix(m)
    assert np.all(np.isfinite(result))
    assert result[0] < -500
    np.testing.assert_allclose(result[1], 0.0)
    np.testing.assert_allclose(result[2], np.log(0.5))

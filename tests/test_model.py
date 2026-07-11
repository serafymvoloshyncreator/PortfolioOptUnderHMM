import numpy as np
import pytest

from regimeopt.hmm.model import GaussianHMM


def test_rejects_transition_rows_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        GaussianHMM(
            initial=np.array([0.5, 0.5]),
            transition=np.array([[0.9, 0.2], [0.3, 0.7]]),  # row 0 sums to 1.1
            means=np.array([[0.0], [1.0]]),
            covariances=np.array([[[1.0]], [[1.0]]]),
        )


def test_rejects_initial_distribution_that_does_not_sum_to_one():
    with pytest.raises(ValueError):
        GaussianHMM(
            initial=np.array([0.5, 0.6]),
            transition=np.array([[0.9, 0.1], [0.3, 0.7]]),
            means=np.array([[0.0], [1.0]]),
            covariances=np.array([[[1.0]], [[1.0]]]),
        )


def test_log_emission_shape_and_values(simple_2state_1d_model):
    model = simple_2state_1d_model
    observations = np.array([[0.0], [3.0], [1.5]])
    log_b = model.log_emission(observations)
    assert log_b.shape == (3, 2)
    # observation exactly at state 0's mean should have higher density
    # under state 0 than under state 1 (means 0.0 vs 3.0, equal variance)
    assert log_b[0, 0] > log_b[0, 1]
    assert log_b[1, 1] > log_b[1, 0]


def test_sample_returns_consistent_shapes(simple_2state_1d_model):
    model = simple_2state_1d_model
    rng = np.random.default_rng(0)
    observations, states = model.sample(100, rng)
    assert observations.shape == (100, 1)
    assert states.shape == (100,)
    assert set(np.unique(states)).issubset({0, 1})


def test_random_init_produces_valid_model(simple_2state_1d_model):
    model = simple_2state_1d_model
    rng = np.random.default_rng(0)
    observations, _ = model.sample(50, rng)
    init_model = GaussianHMM.random_init(n_states=2, n_features=1, observations=observations, rng=rng)
    assert init_model.n_states == 2
    assert init_model.n_features == 1
    np.testing.assert_allclose(init_model.initial.sum(), 1.0)
    np.testing.assert_allclose(init_model.transition.sum(axis=1), 1.0)

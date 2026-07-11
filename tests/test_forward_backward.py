import itertools

import numpy as np

from regimeopt.hmm.forward_backward import (
    filtered_probabilities,
    log_backward,
    log_forward,
    pairwise_posteriors,
    smoothed_probabilities,
)
from regimeopt.hmm.numerics import log_sum_exp


def _brute_force_likelihood_and_smoothed(model, observations):
    """Ground truth by direct enumeration of all state paths (only feasible
    for small T, K) -- P(Y_1:T) and P(X_t=k | Y_1:T) straight from the
    definition of an HMM, with no recursion at all. Anchors the
    forward/backward recursions to the actual definition rather than to
    each other.
    """
    t_len = observations.shape[0]
    k = model.n_states
    log_b = model.log_emission(observations)
    log_pi = np.log(model.initial)
    log_a = np.log(model.transition)

    all_seqs = list(itertools.product(range(k), repeat=t_len))
    log_joint = np.empty(len(all_seqs))
    for idx, seq in enumerate(all_seqs):
        lp = log_pi[seq[0]] + log_b[0, seq[0]]
        for t in range(1, t_len):
            lp += log_a[seq[t - 1], seq[t]] + log_b[t, seq[t]]
        log_joint[idx] = lp

    log_likelihood = log_sum_exp(log_joint)

    gamma = np.zeros((t_len, k))
    for idx, seq in enumerate(all_seqs):
        p = np.exp(log_joint[idx] - log_likelihood)
        for t, state in enumerate(seq):
            gamma[t, state] += p
    return float(log_likelihood), gamma


def test_forward_backward_matches_brute_force_enumeration(simple_2state_1d_model):
    model = simple_2state_1d_model
    rng = np.random.default_rng(42)
    observations, _ = model.sample(6, rng)

    log_b = model.log_emission(observations)
    log_alpha, log_likelihood = log_forward(model, log_b)
    log_beta = log_backward(model, log_b)
    gamma = smoothed_probabilities(log_alpha, log_beta)

    brute_ll, brute_gamma = _brute_force_likelihood_and_smoothed(model, observations)

    np.testing.assert_allclose(log_likelihood, brute_ll, rtol=1e-8)
    np.testing.assert_allclose(gamma, brute_gamma, atol=1e-8)


def test_filtered_and_smoothed_probabilities_are_valid_distributions(simple_2state_1d_model):
    model = simple_2state_1d_model
    rng = np.random.default_rng(0)
    observations, _ = model.sample(50, rng)

    log_b = model.log_emission(observations)
    log_alpha, _ = log_forward(model, log_b)
    log_beta = log_backward(model, log_b)

    filtered = filtered_probabilities(log_alpha)
    smoothed = smoothed_probabilities(log_alpha, log_beta)

    assert np.all(filtered >= 0) and np.all(filtered <= 1)
    assert np.all(smoothed >= 0) and np.all(smoothed <= 1)
    np.testing.assert_allclose(filtered.sum(axis=1), 1.0, rtol=1e-8)
    np.testing.assert_allclose(smoothed.sum(axis=1), 1.0, rtol=1e-8)


def test_filtered_probabilities_do_not_depend_on_future_observations(simple_2state_1d_model):
    """The defining property of filtering: P(X_t|Y_1:t) computed from the
    full series must equal the value computed after truncating the series
    at t. If this fails, the 'filtered' output is secretly using future
    data -- exactly the look-ahead bug the filtering/ vs smoothing split
    in this codebase exists to prevent.
    """
    model = simple_2state_1d_model
    rng = np.random.default_rng(7)
    observations, _ = model.sample(20, rng)

    log_b_full = model.log_emission(observations)
    log_alpha_full, _ = log_forward(model, log_b_full)
    filtered_full = filtered_probabilities(log_alpha_full)

    t = 10
    log_b_prefix = model.log_emission(observations[: t + 1])
    log_alpha_prefix, _ = log_forward(model, log_b_prefix)
    filtered_prefix = filtered_probabilities(log_alpha_prefix)

    np.testing.assert_allclose(filtered_full[t], filtered_prefix[-1], atol=1e-10)


def test_smoothed_probabilities_do_depend_on_future_observations(simple_2state_1d_model):
    """Complementary check: smoothed P(X_t|Y_1:T) is generally NOT equal to
    the truncated-series value -- confirming filtered/smoothed are actually
    different objects, not two names for the same computation.
    """
    model = simple_2state_1d_model
    rng = np.random.default_rng(7)
    observations, _ = model.sample(20, rng)

    log_b_full = model.log_emission(observations)
    log_alpha_full, _ = log_forward(model, log_b_full)
    log_beta_full = log_backward(model, log_b_full)
    smoothed_full = smoothed_probabilities(log_alpha_full, log_beta_full)

    t = 10
    log_b_prefix = model.log_emission(observations[: t + 1])
    log_alpha_prefix, _ = log_forward(model, log_b_prefix)
    log_beta_prefix = log_backward(model, log_b_prefix)
    smoothed_prefix = smoothed_probabilities(log_alpha_prefix, log_beta_prefix)

    assert not np.allclose(smoothed_full[t], smoothed_prefix[-1], atol=1e-6)


def test_pairwise_posteriors_marginalize_to_smoothed_probabilities(simple_2state_1d_model):
    model = simple_2state_1d_model
    rng = np.random.default_rng(3)
    observations, _ = model.sample(30, rng)

    log_b = model.log_emission(observations)
    log_alpha, log_likelihood = log_forward(model, log_b)
    log_beta = log_backward(model, log_b)
    gamma = smoothed_probabilities(log_alpha, log_beta)
    xi = pairwise_posteriors(model, log_b, log_alpha, log_beta, log_likelihood)

    # sum_j xi_t(i, j) = gamma_t(i) for t = 0 .. T-2
    marginal_from_xi = xi.sum(axis=2)
    np.testing.assert_allclose(marginal_from_xi, gamma[:-1], atol=1e-8)

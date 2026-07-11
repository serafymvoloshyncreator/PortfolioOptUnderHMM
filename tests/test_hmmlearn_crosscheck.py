"""Independent verification of hmm/ against hmmlearn.

Not a replacement for our own forward/backward/Viterbi/Baum-Welch
implementation -- hmmlearn is used here purely as a second, independently
implemented reference to catch any bug that both the brute-force tests and
the synthetic-recovery tests happen to miss.
"""

import numpy as np
from hmmlearn.hmm import GaussianHMM as HmmLearnGaussianHMM

from regimeopt.hmm.forward_backward import log_backward, log_forward, smoothed_probabilities
from regimeopt.hmm.model import GaussianHMM


def _matching_hmmlearn_model(initial, transition, means, covariances):
    hl_model = HmmLearnGaussianHMM(n_components=len(initial), covariance_type="full", init_params="")
    hl_model.startprob_ = initial
    hl_model.transmat_ = transition
    hl_model.means_ = means
    hl_model.covars_ = covariances
    return hl_model


def test_log_likelihood_matches_hmmlearn():
    initial = np.array([0.6, 0.4])
    transition = np.array([[0.8, 0.2], [0.3, 0.7]])
    means = np.array([[0.0, 0.0], [4.0, -2.0]])
    covariances = np.array([np.eye(2), np.eye(2) * 1.5])

    model = GaussianHMM(initial=initial, transition=transition, means=means, covariances=covariances)
    rng = np.random.default_rng(0)
    observations, _ = model.sample(500, rng)

    log_b = model.log_emission(observations)
    _, log_likelihood = log_forward(model, log_b)

    hl_model = _matching_hmmlearn_model(initial, transition, means, covariances)
    hl_log_likelihood = hl_model.score(observations)

    np.testing.assert_allclose(log_likelihood, hl_log_likelihood, rtol=1e-6)


def test_smoothed_posteriors_match_hmmlearn_predict_proba():
    # hmmlearn's predict_proba is the smoothed (forward-backward) posterior,
    # i.e. the same object as smoothed_probabilities() here -- NOT the
    # filtered one. Comparing against filtered_probabilities() instead would
    # be a silent bug this test is specifically written to rule out.
    initial = np.array([0.5, 0.5])
    transition = np.array([[0.9, 0.1], [0.1, 0.9]])
    means = np.array([[-1.0], [1.0]])
    covariances = np.array([[[0.5]], [[0.5]]])

    model = GaussianHMM(initial=initial, transition=transition, means=means, covariances=covariances)
    rng = np.random.default_rng(1)
    observations, _ = model.sample(200, rng)

    log_b = model.log_emission(observations)
    log_alpha, _ = log_forward(model, log_b)
    log_beta = log_backward(model, log_b)
    smoothed = smoothed_probabilities(log_alpha, log_beta)

    hl_model = _matching_hmmlearn_model(initial, transition, means, covariances)
    hl_posteriors = hl_model.predict_proba(observations)

    np.testing.assert_allclose(smoothed, hl_posteriors, atol=1e-6)

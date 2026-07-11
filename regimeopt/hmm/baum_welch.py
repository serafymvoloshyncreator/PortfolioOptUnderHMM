"""Baum-Welch parameter estimation (EM for HMMs).

E-step: run log_forward/log_backward once per iteration to get the smoothed
marginals gamma_t(k) = P(X_t=k | Y_1:T) and pairwise posteriors
xi_t(i,j) = P(X_t=i, X_{t+1}=j | Y_1:T) -- both full-sample (smoothed)
quantities, which is correct here: Baum-Welch is offline parameter
estimation, not a decision rule, so using the whole sample is not
look-ahead bias the way it would be in filtering/regime_detector.py.

M-step (closed form for Gaussian emissions):
    pi0_new(k)    = gamma_1(k)
    A_new(i,j)    = sum_t xi_t(i,j) / sum_t gamma_t(i)
    mu_new(k)     = sum_t gamma_t(k) Y_t / sum_t gamma_t(k)
    Sigma_new(k)  = sum_t gamma_t(k) (Y_t-mu_k)(Y_t-mu_k)^T / sum_t gamma_t(k)

Convergence is monitored via the log-likelihood log P(Y_1:T | theta), which
is guaranteed non-decreasing across EM iterations (up to floating point
error) -- this is asserted in tests/test_baum_welch.py as a correctness
check on the implementation itself, not just on convergence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forward_backward import log_backward, log_forward, pairwise_posteriors, smoothed_probabilities
from .model import GaussianHMM


@dataclass
class BaumWelchResult:
    model: GaussianHMM
    log_likelihood_history: list[float]
    n_iter: int
    converged: bool


def _m_step(observations: np.ndarray, gamma: np.ndarray, xi: np.ndarray, cov_reg: float) -> GaussianHMM:
    t_len, k = gamma.shape
    d = observations.shape[1]

    initial_new = gamma[0].copy()
    initial_new /= initial_new.sum()

    xi_sum = xi.sum(axis=0)  # (K, K)
    gamma_i_sum = gamma[:-1].sum(axis=0)  # sum_t gamma_t(i) for t = 1..T-1
    transition_new = xi_sum / gamma_i_sum[:, None]
    transition_new /= transition_new.sum(axis=1, keepdims=True)

    n_k = gamma.sum(axis=0)  # (K,)
    means_new = (gamma.T @ observations) / n_k[:, None]

    covariances_new = np.empty((k, d, d))
    for state in range(k):
        diff = observations - means_new[state]
        weighted = gamma[:, state][:, None] * diff
        cov = (weighted.T @ diff) / n_k[state]
        covariances_new[state] = cov + np.eye(d) * cov_reg

    return GaussianHMM(
        initial=initial_new, transition=transition_new, means=means_new, covariances=covariances_new
    )


def _fit_single(
    observations: np.ndarray,
    init_model: GaussianHMM,
    n_iter: int,
    tol: float,
    cov_reg: float,
) -> BaumWelchResult:
    model = init_model
    history: list[float] = []
    converged = False

    for iteration in range(n_iter):
        log_b = model.log_emission(observations)
        log_alpha, log_likelihood = log_forward(model, log_b)
        log_beta = log_backward(model, log_b)

        gamma = smoothed_probabilities(log_alpha, log_beta)
        xi = pairwise_posteriors(model, log_b, log_alpha, log_beta, log_likelihood)

        history.append(log_likelihood)
        model = _m_step(observations, gamma, xi, cov_reg)

        if iteration > 0 and abs(history[-1] - history[-2]) < tol:
            converged = True
            break

    return BaumWelchResult(model=model, log_likelihood_history=history, n_iter=len(history), converged=converged)


def fit_baum_welch(
    observations: np.ndarray,
    n_states: int,
    rng: np.random.Generator,
    n_iter: int = 200,
    tol: float = 1e-6,
    n_restarts: int = 5,
    cov_reg: float = 1e-6,
) -> BaumWelchResult:
    """Fit a GaussianHMM via EM, keeping the best of `n_restarts` random inits.

    EM only finds a local optimum of the likelihood, and Gaussian-emission
    HMMs have a genuinely multi-modal likelihood surface (label switching
    plus spurious local optima on financial return data). Multi-start is
    the standard, cheap mitigation.
    """
    observations = np.asarray(observations, dtype=float)
    if observations.ndim == 1:
        observations = observations[:, None]
    n_features = observations.shape[1]

    best: BaumWelchResult | None = None
    for _ in range(n_restarts):
        init_model = GaussianHMM.random_init(n_states, n_features, observations, rng)
        result = _fit_single(observations, init_model, n_iter, tol, cov_reg)
        if best is None or result.log_likelihood_history[-1] > best.log_likelihood_history[-1]:
            best = result

    assert best is not None
    return best

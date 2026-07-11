"""Forward and backward recursions, and the two posteriors built from them.

Architectural point of this module (see docs/future_extensions.md and the
project README for the longer version): filtering and smoothing are kept as
textually separate functions on purpose.

    filtered_probabilities(...)  ->  P(X_t | Y_1:t)   "what we know at time t"
    smoothed_probabilities(...)  ->  P(X_t | Y_1:T)   "what we know in hindsight"

Only the filtered distribution is causal -- it uses no information from
after time t, so it is the only one of the two that a portfolio decision at
time t is allowed to depend on. The smoothed distribution (and the pairwise
posteriors xi) are for Baum-Welch parameter estimation and for retrospective
plots ("the model believes a crisis regime was active here"), never for
producing a trading signal. Mixing the two up is the textbook look-ahead
bias for this class of model.
"""

from __future__ import annotations

import numpy as np

from .model import GaussianHMM
from .numerics import log_matrix, log_sum_exp, normalize_log


def log_forward(model: GaussianHMM, log_b: np.ndarray) -> tuple[np.ndarray, float]:
    """Log-space forward recursion.

    alpha_t(k) = P(Y_1, ..., Y_t, X_t = k)
    alpha_1(k) = pi0(k) * b_k(Y_1)
    alpha_t(k) = b_k(Y_t) * sum_i alpha_{t-1}(i) * A(i, k)

    Returns (log_alpha of shape (T, K), total log-likelihood log P(Y_1:T)).
    """
    t_len, k = log_b.shape
    log_pi = log_matrix(model.initial)
    log_a = log_matrix(model.transition)

    log_alpha = np.empty((t_len, k))
    log_alpha[0] = log_pi + log_b[0]
    for t in range(1, t_len):
        # entry (i, j) = log_alpha[t-1, i] + log_A[i, j]; sum out i (axis 0)
        log_alpha[t] = log_sum_exp(log_alpha[t - 1][:, None] + log_a, axis=0) + log_b[t]

    log_likelihood = float(log_sum_exp(log_alpha[-1]))
    return log_alpha, log_likelihood


def log_backward(model: GaussianHMM, log_b: np.ndarray) -> np.ndarray:
    """Log-space backward recursion.

    beta_T(k) = 1
    beta_t(k) = sum_j A(k, j) * b_j(Y_{t+1}) * beta_{t+1}(j)

    Returns log_beta of shape (T, K).
    """
    t_len, k = log_b.shape
    log_a = log_matrix(model.transition)

    log_beta = np.zeros((t_len, k))
    for t in range(t_len - 2, -1, -1):
        # entry (i, j) = log_A[i, j] + log_B[t+1, j] + log_beta[t+1, j]; sum out j (axis 1)
        log_beta[t] = log_sum_exp(log_a + log_b[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)
    return log_beta


def filtered_probabilities(log_alpha: np.ndarray) -> np.ndarray:
    """P(X_t = k | Y_1:t) for every t -- the causal, decision-relevant posterior."""
    return np.exp(normalize_log(log_alpha, axis=1))


def smoothed_probabilities(log_alpha: np.ndarray, log_beta: np.ndarray) -> np.ndarray:
    """P(X_t = k | Y_1:T) for every t -- full-sample posterior, estimation/analysis only."""
    return np.exp(normalize_log(log_alpha + log_beta, axis=1))


def pairwise_posteriors(
    model: GaussianHMM,
    log_b: np.ndarray,
    log_alpha: np.ndarray,
    log_beta: np.ndarray,
    log_likelihood: float,
) -> np.ndarray:
    """xi_t(i, j) = P(X_t = i, X_{t+1} = j | Y_1:T) for t = 1, ..., T-1.

    Consumed only by baum_welch.py to re-estimate the transition matrix.
    Returns array of shape (T-1, K, K).
    """
    t_len, k = log_b.shape
    log_a = log_matrix(model.transition)

    log_xi = np.empty((t_len - 1, k, k))
    for t in range(t_len - 1):
        log_xi[t] = (
            log_alpha[t][:, None]
            + log_a
            + log_b[t + 1][None, :]
            + log_beta[t + 1][None, :]
            - log_likelihood
        )
    return np.exp(log_xi)

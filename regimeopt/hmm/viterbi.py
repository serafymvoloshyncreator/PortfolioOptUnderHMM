"""Viterbi decoding: the single most likely state path X_0:T given Y_1:T.

This is MAP path decoding, not filtering: argmax_x P(X_0:T = x | Y_1:T) is a
different object from the per-time-step filtered marginals in
forward_backward.py, and the two can disagree (a jointly optimal path need
not visit the per-step argmax state at every t). Used here purely for
interpretation/visualization ("the model believes a crisis regime was active
from t1 to t2"), not as an input to any portfolio decision -- decisions use
the causal filtered probabilities, never a full-sample decoded path.
"""

from __future__ import annotations

import numpy as np

from .model import GaussianHMM
from .numerics import log_matrix


def viterbi(model: GaussianHMM, log_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-space Viterbi dynamic program.

    delta_t(k) = max_{x_1:t-1} P(x_1:t-1, X_t = k, Y_1:t)
    delta_1(k) = pi0(k) * b_k(Y_1)
    delta_t(k) = b_k(Y_t) * max_i [ delta_{t-1}(i) * A(i, k) ]

    Returns (states of shape (T,), log_delta of shape (T, K)).
    """
    t_len, k = log_b.shape
    log_pi = log_matrix(model.initial)
    log_a = log_matrix(model.transition)

    log_delta = np.empty((t_len, k))
    psi = np.zeros((t_len, k), dtype=int)

    log_delta[0] = log_pi + log_b[0]
    for t in range(1, t_len):
        # scores[i, j] = log_delta[t-1, i] + log_A[i, j]
        scores = log_delta[t - 1][:, None] + log_a
        psi[t] = np.argmax(scores, axis=0)
        log_delta[t] = np.max(scores, axis=0) + log_b[t]

    states = np.empty(t_len, dtype=int)
    states[-1] = int(np.argmax(log_delta[-1]))
    for t in range(t_len - 2, -1, -1):
        states[t] = psi[t + 1, states[t + 1]]

    return states, log_delta

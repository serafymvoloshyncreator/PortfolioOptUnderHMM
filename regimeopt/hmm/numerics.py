"""Numerically stable log-space primitives used throughout the hmm/ layer.

All forward/backward recursions in this package operate in log-space via
log-sum-exp. On a return series of even moderate length, the raw (unscaled)
forward probabilities underflow to exactly 0.0 in double precision within a
few hundred steps (each step multiplies by transition and emission densities
that are all < 1). Rabiner's classic fix is per-step rescaling; the
log-space formulation used here is algebraically equivalent but keeps every
intermediate quantity as a log-probability, which is what forward_backward.py,
viterbi.py and baum_welch.py all build on.
"""

from __future__ import annotations

import numpy as np


def log_sum_exp(a: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    """Compute log(sum(exp(a))) along an axis without overflow/underflow.

    -inf entries (log of a zero-probability event) are handled correctly:
    they simply do not contribute to the sum.
    """
    a = np.asarray(a, dtype=float)
    a_max = np.amax(a, axis=axis, keepdims=True)
    # rows that are all -inf would otherwise produce nan from (-inf) - (-inf)
    a_max_safe = np.where(np.isfinite(a_max), a_max, 0.0)
    summed = np.sum(np.exp(a - a_max_safe), axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        # summed == 0 here means every entry along axis was -inf; log(0) = -inf
        # is the mathematically correct result, not an error condition.
        out = np.log(summed) + a_max_safe
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def normalize_log(log_p: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return log_p normalized so exp(log_p) sums to 1 along `axis`."""
    return log_p - log_sum_exp(log_p, axis=axis, keepdims=True)


def log_matrix(m: np.ndarray, eps: float = 1e-300) -> np.ndarray:
    """log() of a probability matrix/vector, mapping exact zeros to -inf safely."""
    m = np.asarray(m, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(np.clip(m, eps, None))

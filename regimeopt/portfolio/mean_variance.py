"""Classical (unconditional) Markowitz mean-variance optimization.

This is the benchmark strategy in backtest/benchmarks.py: a single mu, Sigma
estimated from the full (or trailing-window) return history, ignoring
regimes entirely. regime_aware.py solves the same objective but with
regime-conditional/mixed mu, Sigma -- comparing against this module is the
whole point of the backtest.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .constraints import budget_constraint, no_short_selling_bounds


def max_sharpe_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float = 0.0,
    short_selling_allowed: bool = False,
) -> np.ndarray:
    """argmax_w (w'mu - r_f) / sqrt(w'Cov w) subject to sum(w) = 1, w >= 0.

    Solved via SLSQP on the negative Sharpe ratio rather than the usual
    two-step (min-variance frontier + tangency) construction, since the
    no-short-selling constraint breaks the closed-form tangency portfolio
    formula anyway.
    """
    n = mu.shape[0]
    w0 = np.full(n, 1.0 / n)

    def negative_sharpe(w: np.ndarray) -> float:
        ret = w @ mu - risk_free_rate
        vol = np.sqrt(w @ cov @ w)
        return -ret / vol if vol > 1e-12 else 1e6

    constraints = [budget_constraint(n)]
    bounds = no_short_selling_bounds(n) if not short_selling_allowed else [(-1.0, 1.0)] * n

    result = minimize(negative_sharpe, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"mean-variance optimization failed: {result.message}")
    return result.x


def min_variance_weights(cov: np.ndarray, short_selling_allowed: bool = False) -> np.ndarray:
    """argmin_w w'Cov w subject to sum(w) = 1, w >= 0."""
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)

    constraints = [budget_constraint(n)]
    bounds = no_short_selling_bounds(n) if not short_selling_allowed else [(-1.0, 1.0)] * n

    result = minimize(lambda w: w @ cov @ w, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise RuntimeError(f"min-variance optimization failed: {result.message}")
    return result.x

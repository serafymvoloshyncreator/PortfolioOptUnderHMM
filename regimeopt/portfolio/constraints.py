"""Shared constraint/bound builders for the mean-variance QPs.

Kept out of mean_variance.py and regime_aware.py so both solvers build
constraints identically -- important once they are compared against each
other in a backtest, since differing constraint sets would confound the
comparison.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint


def budget_constraint(n_assets: int) -> LinearConstraint:
    """sum(w) == 1."""
    return LinearConstraint(np.ones((1, n_assets)), lb=1.0, ub=1.0)


def no_short_selling_bounds(n_assets: int) -> list[tuple[float, float]]:
    """0 <= w_i <= 1 for every asset."""
    return [(0.0, 1.0)] * n_assets

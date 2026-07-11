"""Baseline strategies the regime-aware portfolio must be compared against.

Deferred until backtest/engine.py exists to run them through. Planned:
buy-and-hold (fixed initial weights, no rebalancing), equal-weight
(rebalanced to 1/n each period), and static Markowitz (portfolio.mean_variance
fit once on the full trailing history, not regime-conditional). A regime-aware
strategy that cannot beat all three, net of turnover costs, over a window
containing 2008 and 2020 is a real (and acceptable, per the project's own
framing) possible outcome -- these benchmarks are what would make that
verdict measurable rather than assumed.
"""

from __future__ import annotations

import numpy as np


def buy_and_hold_weights(n_assets: int) -> np.ndarray:
    return np.full(n_assets, 1.0 / n_assets)


def equal_weight_rebalanced(n_assets: int) -> np.ndarray:
    return np.full(n_assets, 1.0 / n_assets)

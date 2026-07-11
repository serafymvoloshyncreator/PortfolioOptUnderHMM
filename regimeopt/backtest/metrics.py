"""Performance metrics for an equity curve -- Sharpe, Sortino, max drawdown, turnover.

Standard definitions, no regime-specific logic; deferred until
backtest/engine.py produces something to measure. Kept as a separate module
(rather than folded into engine.py) so the same metrics can score both the
regime-aware strategies and the benchmarks in benchmarks.py identically.
"""

from __future__ import annotations

import numpy as np


def sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 52) -> float:
    excess = returns - risk_free_rate / periods_per_year
    if excess.std(ddof=1) < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * excess.mean() / excess.std(ddof=1))


def sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 52) -> float:
    excess = returns - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    downside_std = downside.std(ddof=1) if downside.size > 1 else 0.0
    if downside_std < 1e-12:
        return 0.0
    return float(np.sqrt(periods_per_year) * excess.mean() / downside_std)


def max_drawdown(equity_curve: np.ndarray) -> float:
    running_max = np.maximum.accumulate(equity_curve)
    drawdown = equity_curve / running_max - 1.0
    return float(drawdown.min())


def turnover(weights_history: np.ndarray) -> float:
    """Average per-rebalance L1 turnover sum_i |w_t(i) - w_{t-1}(i)|."""
    diffs = np.abs(np.diff(weights_history, axis=0)).sum(axis=1)
    return float(diffs.mean())

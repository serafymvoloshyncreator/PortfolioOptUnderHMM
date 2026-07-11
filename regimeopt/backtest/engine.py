"""Walk-forward backtest engine -- interface designed, not yet implemented.

This is the heaviest computational component of the whole project (a fresh
Baum-Welch refit every REFIT_FREQUENCY_WEEKS steps of a walk-forward loop,
see filtering/regime_detector.py) and its exact design -- rebalancing
frequency, transaction cost model, which strategies to compare -- is
genuinely Fachpraktikum content to work out with Prof. Sass rather than a
prep-phase task. The layer below it (regime_detector.walk_forward_filter)
is already implemented and is what this engine will call at each
rebalancing date.

Planned loop, for each rebalancing date t in the backtest window:
    1. pi_t <- filtering.regime_detector output at t (already computed causally)
    2. w_t  <- portfolio.regime_aware.{moment_mixing,weight_mixing}_weights(pi_t, ...)
               or portfolio.mean_variance for the unconditional benchmark
    3. apply w_t to realized returns over (t, t+1], net of transaction costs
       from turnover |w_t - w_{t-1}|
    4. accumulate into an equity curve for backtest.metrics to summarize
"""

from __future__ import annotations

import numpy as np


def run_walk_forward_backtest(*args, **kwargs) -> np.ndarray:
    raise NotImplementedError(
        "Backtest loop is designed (see module docstring) but not implemented -- "
        "planned as Fachpraktikum work, not prep-phase work."
    )

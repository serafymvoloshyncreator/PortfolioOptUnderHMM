"""Causal regime filtering: the only place in the codebase allowed to hand
regime probabilities to a portfolio decision.

Everything in regimeopt.hmm is a general-purpose algorithm library that can
compute both filtered (P(X_t|Y_1:t)) and smoothed (P(X_t|Y_1:T)) posteriors.
This module enforces the architectural rule described in the project README:
walk_forward_filter() below returns, for each t, only quantities computable
from observations[:t+1] -- it never touches log_backward or the smoothed
posterior. That is what makes its output safe to feed into
portfolio/regime_aware.py without look-ahead bias.

Re-estimating HMM parameters (Baum-Welch) at every single time step would be
the "most correct" version of online filtering but is computationally
wasteful and arguably overfits to noise between refits; re-estimating only
every REFIT_FREQUENCY steps and freezing parameters for forward-only
filtering in between is a deliberate realism/compute tradeoff, explicitly
flagged here rather than hidden -- worth discussing with Prof. Sass as a
concrete modeling choice for the Fachpraktikum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..hmm.baum_welch import fit_baum_welch
from ..hmm.forward_backward import filtered_probabilities, log_forward
from ..hmm.model import GaussianHMM


@dataclass
class WalkForwardResult:
    filtered_probabilities: np.ndarray  # (T, K), rows before min_train are NaN
    refit_times: list[int]
    final_model: GaussianHMM


def walk_forward_filter(
    observations: np.ndarray,
    n_states: int,
    rng: np.random.Generator,
    min_train: int,
    refit_frequency: int,
    baum_welch_kwargs: dict | None = None,
) -> WalkForwardResult:
    """Causal regime-probability path: refit periodically, filter in between.

    For every t >= min_train, filtered_probabilities[t] = P(X_t | Y_1:t+1)
    computed from a model fitted using only observations[:refit_t] for some
    refit_t <= t -- never using data beyond t. This is what makes the output
    a legitimate input to a trading/portfolio decision made at time t.
    """
    observations = np.asarray(observations, dtype=float)
    if observations.ndim == 1:
        observations = observations[:, None]
    t_len = observations.shape[0]
    kwargs = baum_welch_kwargs or {}

    filtered = np.full((t_len, n_states), np.nan)
    refit_times: list[int] = []
    model: GaussianHMM | None = None

    for t in range(min_train, t_len):
        needs_refit = model is None or (t - min_train) % refit_frequency == 0
        if needs_refit:
            result = fit_baum_welch(observations[: t + 1], n_states, rng, **kwargs)
            model = result.model
            refit_times.append(t)

        log_b = model.log_emission(observations[: t + 1])
        log_alpha, _ = log_forward(model, log_b)
        filtered[t] = filtered_probabilities(log_alpha)[-1]

    assert model is not None
    return WalkForwardResult(filtered_probabilities=filtered, refit_times=refit_times, final_model=model)

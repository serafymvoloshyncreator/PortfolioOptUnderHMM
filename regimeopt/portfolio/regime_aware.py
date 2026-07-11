"""Regime-aware portfolio construction from filtered regime probabilities.

Consumes only the causal output of filtering/regime_detector.py
(pi_t = P(X_t=k | Y_1:t)) -- never a smoothed posterior. Implements the two
approaches worth comparing in the backtest rather than picking one
arbitrarily, since which one dominates is itself an empirical question,
not something to assume:

moment_mixing:
    mu_mix   = sum_k pi_t(k) mu_k
    cov_mix  = sum_k pi_t(k) [Cov_k + (mu_k - mu_mix)(mu_k - mu_mix)']
    then a single mean-variance QP on (mu_mix, cov_mix).

    The second term of cov_mix is the between-regime dispersion -- the
    extra risk that comes specifically from *not knowing* which regime is
    active. Dropping it (i.e. naively using sum_k pi_t(k) Cov_k as the
    covariance) understates risk whenever regimes have different means,
    and silently throws away the one quantity that makes this "partial
    information" rather than "average-case" portfolio choice.

weight_mixing:
    solve the mean-variance QP separately in each regime k (using mu_k,
    Cov_k as if that regime were certain), then average the resulting
    weight vectors with weights pi_t(k).

Both take regime-conditional mu_k, Cov_k (from a fitted GaussianHMM,
typically estimated on the full asset universe conditional on the
regime index's decoded/filtered state) and the current filtered
distribution pi_t, and return a single portfolio weight vector.
"""

from __future__ import annotations

import numpy as np

from .mean_variance import max_sharpe_weights


def moment_mixing_weights(
    pi_t: np.ndarray,
    regime_means: np.ndarray,
    regime_covariances: np.ndarray,
    risk_free_rate: float = 0.0,
    short_selling_allowed: bool = False,
) -> np.ndarray:
    """Mix regime-conditional moments by pi_t, then solve one mean-variance QP."""
    mu_mix = np.tensordot(pi_t, regime_means, axes=(0, 0))  # (d,)

    diff = regime_means - mu_mix  # (K, d)
    between_regime = np.einsum("k,ki,kj->ij", pi_t, diff, diff)
    within_regime = np.tensordot(pi_t, regime_covariances, axes=(0, 0))
    cov_mix = within_regime + between_regime

    return max_sharpe_weights(mu_mix, cov_mix, risk_free_rate, short_selling_allowed)


def weight_mixing_weights(
    pi_t: np.ndarray,
    regime_means: np.ndarray,
    regime_covariances: np.ndarray,
    risk_free_rate: float = 0.0,
    short_selling_allowed: bool = False,
) -> np.ndarray:
    """Solve one mean-variance QP per regime, then mix the resulting weights by pi_t."""
    n_states, n_assets = regime_means.shape
    weights_per_regime = np.empty((n_states, n_assets))
    for k in range(n_states):
        weights_per_regime[k] = max_sharpe_weights(
            regime_means[k], regime_covariances[k], risk_free_rate, short_selling_allowed
        )
    return pi_t @ weights_per_regime

"""Plotting helpers for HMM diagnostics, used by notebooks/01_synthetic_validation.ipynb."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_regime_probabilities(
    probabilities: np.ndarray,
    true_states: np.ndarray | None = None,
    title: str = "Regime probabilities",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Stacked-area plot of P(X_t = k | ...) over time, one color per state.

    If true_states is given (synthetic-data validation only), overlays the
    ground-truth state as a step line so a visual match/mismatch is obvious.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.5))

    t_len, k = probabilities.shape
    ax.stackplot(np.arange(t_len), probabilities.T, labels=[f"state {i}" for i in range(k)], alpha=0.75)

    if true_states is not None:
        ax2 = ax.twinx()
        ax2.step(np.arange(t_len), true_states, where="post", color="black", linewidth=1.0, label="true state")
        ax2.set_ylim(-0.5, k - 0.5)
        ax2.set_yticks(range(k))
        ax2.set_ylabel("true state")

    ax.set_xlim(0, t_len - 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(state)")
    ax.set_xlabel("t")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    return ax


def plot_log_likelihood(history: list[float], ax: plt.Axes | None = None) -> plt.Axes:
    """Baum-Welch log-likelihood per EM iteration -- should be monotone non-decreasing."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history, marker="o", markersize=3)
    ax.set_xlabel("EM iteration")
    ax.set_ylabel("log-likelihood")
    ax.set_title("Baum-Welch convergence")
    return ax

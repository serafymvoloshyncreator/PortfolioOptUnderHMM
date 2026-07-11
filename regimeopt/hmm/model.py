"""Parameter container for a Gaussian-emission Hidden Markov Model.

State space: X_t in {0, ..., K-1}, a Markov chain with transition matrix A
(A[i, j] = P(X_t = j | X_{t-1} = i)) and initial distribution pi0.
Observations: Y_t | X_t = k ~ N(mu_k, Sigma_k) in R^d, conditionally
independent given the state path (the standard HMM emission assumption).

This module only holds parameters and evaluates the emission density. The
filtering/smoothing/decoding/estimation algorithms that consume a
GaussianHMM live in forward_backward.py, viterbi.py and baum_welch.py
respectively -- kept separate so that P(X_t | Y_1:t) (filtering, used for
decisions) and P(X_t | Y_1:T) (smoothing, used only for parameter
estimation and post-hoc analysis) are never accidentally conflated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import multivariate_normal


@dataclass
class GaussianHMM:
    initial: np.ndarray       # (K,)          pi0[k] = P(X_0 = k)
    transition: np.ndarray    # (K, K)        A[i, j] = P(X_t = j | X_{t-1} = i)
    means: np.ndarray         # (K, d)
    covariances: np.ndarray   # (K, d, d)

    def __post_init__(self) -> None:
        self.initial = np.asarray(self.initial, dtype=float)
        self.transition = np.asarray(self.transition, dtype=float)
        self.means = np.asarray(self.means, dtype=float)
        self.covariances = np.asarray(self.covariances, dtype=float)

        k = self.initial.shape[0]
        if self.transition.shape != (k, k):
            raise ValueError(f"transition must be ({k},{k}), got {self.transition.shape}")
        if self.means.shape[0] != k:
            raise ValueError("means must have K rows matching initial")
        if self.covariances.shape[0] != k:
            raise ValueError("covariances must have K entries matching initial")
        if not np.allclose(self.initial.sum(), 1.0, atol=1e-8):
            raise ValueError("initial distribution must sum to 1")
        if not np.allclose(self.transition.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("each row of transition must sum to 1")

    @property
    def n_states(self) -> int:
        return self.initial.shape[0]

    @property
    def n_features(self) -> int:
        return self.means.shape[1]

    def log_emission(self, observations: np.ndarray) -> np.ndarray:
        """log P(Y_t | X_t = k) for every t, k. Returns array of shape (T, K)."""
        observations = np.asarray(observations, dtype=float)
        if observations.ndim == 1:
            observations = observations[:, None]
        t = observations.shape[0]
        log_b = np.empty((t, self.n_states))
        for k in range(self.n_states):
            cov_k = self.covariances[k]
            # allow_singular=False on purpose: a singular emission covariance
            # means the M-step collapsed a state onto a hyperplane, which is
            # a modeling failure worth surfacing loudly rather than papering over.
            log_b[:, k] = multivariate_normal.logpdf(
                observations, mean=self.means[k], cov=cov_k
            )
        return log_b

    def sample(self, n_steps: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw a synthetic path (observations, hidden states) from the model.

        Used exclusively for validating the filtering/decoding/estimation
        code against ground truth -- never fed into anything downstream
        that also consumes real market data.
        """
        states = np.empty(n_steps, dtype=int)
        observations = np.empty((n_steps, self.n_features))
        states[0] = rng.choice(self.n_states, p=self.initial)
        for t in range(n_steps):
            if t > 0:
                states[t] = rng.choice(self.n_states, p=self.transition[states[t - 1]])
            observations[t] = rng.multivariate_normal(
                self.means[states[t]], self.covariances[states[t]]
            )
        return observations, states

    @classmethod
    def random_init(
        cls,
        n_states: int,
        n_features: int,
        observations: np.ndarray,
        rng: np.random.Generator,
    ) -> "GaussianHMM":
        """A data-informed random initializer for Baum-Welch.

        Means are drawn from random observed data points (not pure noise) and
        covariances are set to the pooled sample covariance, scaled down --
        this alone avoids most of the "EM converges to a degenerate single
        point-mass state" failure mode on financial return data.
        """
        observations = np.asarray(observations, dtype=float)
        if observations.ndim == 1:
            observations = observations[:, None]

        idx = rng.choice(observations.shape[0], size=n_states, replace=False)
        means = observations[idx].copy()

        pooled_cov = np.cov(observations, rowvar=False).reshape(n_features, n_features)
        covariances = np.stack([pooled_cov * 0.5 + np.eye(n_features) * 1e-6 for _ in range(n_states)])

        initial = np.full(n_states, 1.0 / n_states)
        transition = rng.dirichlet(np.ones(n_states) * n_states, size=n_states)

        return cls(initial=initial, transition=transition, means=means, covariances=covariances)

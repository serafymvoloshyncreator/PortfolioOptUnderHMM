import itertools

import numpy as np

from regimeopt.hmm.model import GaussianHMM
from regimeopt.hmm.viterbi import viterbi


def _brute_force_viterbi(model, observations):
    t_len = observations.shape[0]
    k = model.n_states
    log_b = model.log_emission(observations)
    log_pi = np.log(model.initial)
    log_a = np.log(model.transition)

    best_lp = -np.inf
    best_seq = None
    for seq in itertools.product(range(k), repeat=t_len):
        lp = log_pi[seq[0]] + log_b[0, seq[0]]
        for t in range(1, t_len):
            lp += log_a[seq[t - 1], seq[t]] + log_b[t, seq[t]]
        if lp > best_lp:
            best_lp = lp
            best_seq = seq
    return np.array(best_seq), best_lp


def test_viterbi_matches_brute_force_map_path(simple_2state_1d_model):
    model = simple_2state_1d_model
    rng = np.random.default_rng(11)
    observations, _ = model.sample(7, rng)
    log_b = model.log_emission(observations)

    states, log_delta = viterbi(model, log_b)
    brute_states, brute_lp = _brute_force_viterbi(model, observations)

    np.testing.assert_array_equal(states, brute_states)
    np.testing.assert_allclose(np.max(log_delta[-1]), brute_lp, rtol=1e-8)


def test_viterbi_recovers_well_separated_persistent_regimes():
    """Sanity check on well-separated, persistent regimes (large mean gap,
    high self-transition probability): Viterbi decoding accuracy against
    the ground-truth path should be high. This is the kind of check that
    would catch a sign error or an off-by-one in the backpointer traceback
    that the brute-force comparison on tiny T might miss by luck.
    """
    model = GaussianHMM(
        initial=np.array([0.5, 0.5]),
        transition=np.array([[0.97, 0.03], [0.03, 0.97]]),
        means=np.array([[-5.0], [5.0]]),
        covariances=np.array([[[1.0]], [[1.0]]]),
    )
    rng = np.random.default_rng(5)
    observations, true_states = model.sample(200, rng)
    log_b = model.log_emission(observations)
    decoded, _ = viterbi(model, log_b)

    accuracy = np.mean(decoded == true_states)
    assert accuracy > 0.95

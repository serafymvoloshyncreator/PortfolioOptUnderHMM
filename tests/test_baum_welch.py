import numpy as np

from regimeopt.hmm.baum_welch import fit_baum_welch
from regimeopt.hmm.model import GaussianHMM
from regimeopt.hmm.viterbi import viterbi


def test_log_likelihood_is_nondecreasing_across_em_iterations():
    """Fundamental EM correctness property: each M-step cannot decrease the
    log-likelihood. Checked as an implementation-correctness test, not just
    as evidence of convergence -- a bug in the E-step or M-step formulas
    will typically show up as an occasional decrease long before it shows
    up as visibly wrong recovered parameters.
    """
    rng = np.random.default_rng(0)
    true_model = GaussianHMM(
        initial=np.array([0.5, 0.5]),
        transition=np.array([[0.9, 0.1], [0.15, 0.85]]),
        means=np.array([[-2.0], [2.0]]),
        covariances=np.array([[[1.0]], [[1.0]]]),
    )
    observations, _ = true_model.sample(300, rng)

    result = fit_baum_welch(observations, n_states=2, rng=rng, n_restarts=1, n_iter=50)
    history = np.array(result.log_likelihood_history)
    diffs = np.diff(history)
    assert np.all(diffs > -1e-6), f"log-likelihood decreased at some EM step: min diff {diffs.min()}"


def test_baum_welch_recovers_synthetic_means_up_to_label_switching():
    """Generate from a known 2-state 1D HMM and check EM recovers the means.
    State labels 0/1 are not identifiable from data alone (only the
    partition into two regimes is), so means are sorted before comparison.
    """
    rng = np.random.default_rng(123)
    true_means = np.array([[-3.0], [3.0]])
    true_model = GaussianHMM(
        initial=np.array([0.5, 0.5]),
        transition=np.array([[0.95, 0.05], [0.05, 0.95]]),
        means=true_means,
        covariances=np.array([[[1.0]], [[1.0]]]),
    )
    observations, _ = true_model.sample(2000, rng)

    result = fit_baum_welch(observations, n_states=2, rng=rng, n_restarts=5, n_iter=100)
    fitted_means = np.sort(result.model.means[:, 0])
    true_means_sorted = np.sort(true_means[:, 0])

    np.testing.assert_allclose(fitted_means, true_means_sorted, atol=0.3)


def test_baum_welch_plus_viterbi_decodes_true_regimes_with_high_accuracy():
    """End-to-end validation of the full pipeline used later by
    filtering/regime_detector.py: fit parameters via EM on data where the
    ground-truth path is known, decode with Viterbi, and check the decoded
    path recovers the true regimes (up to a global label swap).
    """
    rng = np.random.default_rng(99)
    true_model = GaussianHMM(
        initial=np.array([0.5, 0.5]),
        transition=np.array([[0.97, 0.03], [0.03, 0.97]]),
        means=np.array([[-4.0], [4.0]]),
        covariances=np.array([[[1.0]], [[1.0]]]),
    )
    observations, true_states = true_model.sample(1000, rng)
    result = fit_baum_welch(observations, n_states=2, rng=rng, n_restarts=3, n_iter=100)

    log_b = result.model.log_emission(observations)
    decoded, _ = viterbi(result.model, log_b)

    accuracy = max(np.mean(decoded == true_states), np.mean(decoded != true_states))
    assert accuracy > 0.9

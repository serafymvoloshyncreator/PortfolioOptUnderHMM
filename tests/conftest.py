import numpy as np
import pytest

from regimeopt.hmm.model import GaussianHMM


@pytest.fixture
def simple_2state_1d_model() -> GaussianHMM:
    """A small, well-defined 2-state 1D Gaussian HMM used across tests.

    Deliberately asymmetric (initial dist, transition rows, means) so that
    bugs which only show up when things aren't symmetric/coincidentally
    equal (e.g. a transposed transition matrix) are actually caught.
    """
    return GaussianHMM(
        initial=np.array([0.6, 0.4]),
        transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
        means=np.array([[0.0], [3.0]]),
        covariances=np.array([[[1.0]], [[1.0]]]),
    )

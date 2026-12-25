"""The Bayesian optimiser must not depend on the offset of the objective."""
import numpy as np

from ai.optimizer import GaussianProcessRegressor, bayesian_optimization

BOUNDS = [(0.0, 1.0)] * 3


def _objective(offset):
    centre = np.array([0.31, 0.62, 0.45])
    return lambda x: offset - 3.0 * float(np.sum((np.asarray(x) - centre) ** 2))


def test_far_from_data_prediction_returns_to_mean():
    X = np.random.default_rng(0).random((12, 3))
    y = 20.0 + X[:, 0]
    gp = GaussianProcessRegressor(noise=1e-4)
    gp.fit(X, y)
    mean, std = gp.predict(np.full((1, 3), 50.0), return_std=True)
    assert abs(mean[0] - y.mean()) < 1e-6
    assert abs(std[0] - y.std()) < 1e-6


def test_search_is_independent_of_offset():
    found = []
    for offset in (0.0, 20.0):
        np.random.seed(1)
        _, value, _, _ = bayesian_optimization(_objective(offset), BOUNDS, 8, 15)
        found.append(offset - value)
    assert abs(found[0] - found[1]) < 1e-3
    assert found[1] < 0.05

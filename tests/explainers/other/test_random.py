"""Unit tests for the Random explainer."""

import numpy as np

from shap.explainers.other import Random


def _model(x):
    return x.sum(1)


def test_constant_gives_same_attributions_for_every_row():
    """With constant=True every row must get the same random attributions."""
    rs = np.random.RandomState(0)
    X = rs.randn(20, 3)

    explainer = Random(_model, X, constant=True)
    values = explainer(X[:5]).values

    assert values.shape == (5, 3)
    np.testing.assert_array_equal(values, np.tile(values[0], (5, 1)))

    # later calls reuse the same attributions
    np.testing.assert_array_equal(explainer(X[5:7]).values[0], values[0])


def test_not_constant_gives_different_attributions_per_row():
    """By default each row gets its own random attributions."""
    rs = np.random.RandomState(0)
    X = rs.randn(20, 3)

    explainer = Random(_model, X)
    values = explainer(X[:5]).values

    assert values.shape == (5, 3)
    assert not np.allclose(values, values[0])

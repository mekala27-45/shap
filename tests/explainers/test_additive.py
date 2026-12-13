"""Unit tests for the Additive explainer."""

import numpy as np

import shap


def _additive_model(X):
    """Two outputs, each a sum of one term per feature."""
    first = X @ np.array([1.0, 2.0, 3.0]) + 1.0
    second = (X**2) @ np.array([1.0, -1.0, 0.5]) - 0.5
    return np.stack([first, second], axis=1)


def test_single_output_matches_exact():
    rs = np.random.RandomState(0)
    X = rs.randn(20, 3)
    masker = shap.maskers.Independent(X)

    def model(X):
        return _additive_model(X)[:, 0]

    additive = shap.explainers.AdditiveExplainer(model, masker)(X[:5])
    exact = shap.explainers.ExactExplainer(model, masker)(X[:5])

    assert additive.shape == (5, 3)
    np.testing.assert_allclose(additive.values, exact.values, atol=1e-10)
    np.testing.assert_allclose(additive.base_values, exact.base_values, atol=1e-10)


def test_multi_output_matches_exact():
    rs = np.random.RandomState(0)
    X = rs.randn(20, 3)
    masker = shap.maskers.Independent(X)

    additive = shap.explainers.AdditiveExplainer(_additive_model, masker)(X[:5])
    exact = shap.explainers.ExactExplainer(_additive_model, masker)(X[:5])

    assert additive.shape == (5, 3, 2)
    np.testing.assert_allclose(additive.values, exact.values, atol=1e-10)
    np.testing.assert_allclose(additive.base_values, exact.base_values, atol=1e-10)
    np.testing.assert_allclose(
        additive.values.sum(1) + additive.base_values,
        _additive_model(X[:5]),
        atol=1e-10,
    )

"""Unit tests for the Sampling explainer."""

import numpy as np
import pandas as pd
import pytest

import shap


def test_null_model_small():
    explainer = shap.SamplingExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 4)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_null_model_small_pandas_dataframe():
    explainer = shap.SamplingExplainer(lambda x: pd.DataFrame(np.zeros(x.shape[0])), np.ones((2, 4)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_null_model_small_pandas_series():
    explainer = shap.SamplingExplainer(lambda x: pd.Series(np.zeros(x.shape[0])), np.ones((2, 4)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_null_model_small_new():
    explainer = shap.explainers.SamplingExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 4)), nsamples=100)
    shap_values = explainer(np.ones((1, 4)))
    assert np.sum(np.abs(shap_values.values)) < 1e-8


def test_null_model():
    explainer = shap.SamplingExplainer(lambda x: np.zeros(x.shape[0]), np.ones((2, 10)), nsamples=100)
    shap_values = explainer.shap_values(np.ones((1, 10)))
    assert np.sum(np.abs(shap_values)) < 1e-8


def test_front_page_model_agnostic():
    sklearn = pytest.importorskip("sklearn")
    train_test_split = pytest.importorskip("sklearn.model_selection").train_test_split

    # print the JS visualization code to the notebook
    shap.initjs()

    # train a SVM classifier
    X_train, X_test, Y_train, _ = train_test_split(*shap.datasets.iris(), test_size=0.2, random_state=0)
    svm = sklearn.svm.SVC(kernel="rbf", probability=True)
    svm.fit(X_train, Y_train)

    # use Kernel SHAP to explain test set predictions
    explainer = shap.SamplingExplainer(svm.predict_proba, X_train, nsamples=100)
    explainer.shap_values(X_test)


def _linear_model(x):
    x = np.asarray(x)
    return x[:, 0] + 2 * x[:, 1] - x[:, 2]


def test_call_base_values_one_per_row():
    rng = np.random.default_rng(0)
    background = rng.normal(size=(10, 3))
    X = rng.normal(size=(4, 3))
    explanation = shap.SamplingExplainer(_linear_model, background)(X, nsamples=200)

    assert explanation.base_values.shape == (4,)
    assert np.allclose(explanation.base_values, _linear_model(background).mean())
    assert np.allclose(explanation[1:].base_values, explanation.base_values[1:])


def test_call_base_values_multi_output_slicing():
    rng = np.random.default_rng(0)
    background = rng.normal(size=(10, 3))
    X = rng.normal(size=(4, 3))

    def model(x):
        x = np.asarray(x)
        return np.stack([_linear_model(x), 3 * x[:, 2]], axis=1)

    explanation = shap.SamplingExplainer(model, background)(X, nsamples=200)
    expected = model(background).mean(0)

    assert explanation.shape == (4, 3, 2)
    assert explanation.base_values.shape == (4, 2)
    assert np.allclose(explanation[0].base_values, expected)
    assert np.allclose(explanation[:, :, 1].base_values, np.full(4, expected[1]))
    assert np.allclose(explanation[1:].base_values, np.tile(expected, (3, 1)))
    # values plus base values should still add up to the model output for every row and output
    assert np.allclose(explanation.values.sum(1) + explanation.base_values, model(X))

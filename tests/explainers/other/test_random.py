"""Unit tests for the Random explainer."""

import numpy as np

import shap
from shap.explainers.other import Random


def test_call_args_do_not_leak_to_other_explainers():
    """Default call arguments given to one Random explainer must stay local to it."""
    rs = np.random.RandomState(0)
    X = rs.randn(20, 3)

    def model(x):
        return x.sum(1)

    base_defaults = dict(shap.Explainer.__call__.__kwdefaults__)

    explainer = Random(model, X, max_evals=7, silent=True)
    assert explainer.__call__.__kwdefaults__["max_evals"] == 7
    assert explainer.__call__.__kwdefaults__["silent"] is True

    # the shared base class and a fresh Random explainer keep the original defaults
    assert shap.Explainer.__call__.__kwdefaults__ == base_defaults
    assert Random(model, X).__call__.__kwdefaults__ == base_defaults

    explanation = explainer(X[:2])
    assert explanation.values.shape == (2, 3)

"""This file contains tests for coalition explainer."""

import numpy as np
import pandas as pd
from conftest import compare_numpy_outputs_against_baseline

import shap
from shap.explainers._coalition import create_partition_hierarchy

from . import common


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_single_output():
    coalition_tree = {
        "Demographics": ["Sex", "Age", "Race", "Marital Status", "Education-Num"],
        "Work": ["Occupation", "Workclass", "Hours per week"],
        "Finance": ["Capital Gain", "Capital Loss"],
        "Residence": ["Country"],
    }
    model, data = common.basic_xgboost_scenario(100)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    masker = shap.maskers.Partition(data)
    masker.feature_names = features
    return common.test_additivity(
        shap.explainers.CoalitionExplainer, model.predict, masker, data, partition_tree=coalition_tree
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_multiple_output():
    coalition_tree = {
        "Demographics": ["Sex", "Age", "Race", "Marital Status", "Education-Num"],
        "Work": ["Occupation", "Workclass", "Hours per week"],
        "Finance": ["Capital Gain", "Capital Loss"],
        "Residence": ["Country"],
    }
    model, data = common.basic_xgboost_scenario(100)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    masker = shap.maskers.Partition(data)
    masker.feature_names = features
    return common.test_additivity(
        shap.explainers.CoalitionExplainer, model.predict_proba, masker, data, partition_tree=coalition_tree
    )


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_exact_match():
    model, data = common.basic_xgboost_scenario(50)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    data = pd.DataFrame(data, columns=features)
    exact_explainer = shap.explainers.ExactExplainer(model.predict, data)
    shap_values = exact_explainer(data)

    flat_hierarchy = {}
    for name in features:
        flat_hierarchy[name] = name

    partition_masker = shap.maskers.Partition(data)
    partition_masker.feature_names = features
    partition_explainer_f = shap.CoalitionExplainer(model.predict, partition_masker, partition_tree=flat_hierarchy)
    flat_winter_values = partition_explainer_f(data)
    assert np.allclose(shap_values.values, flat_winter_values.values)
    return shap_values


@compare_numpy_outputs_against_baseline(func_file=__file__)
def test_tabular_coalition_partition_match():
    model, data = common.basic_xgboost_scenario(50)
    X, _ = shap.datasets.adult()
    features = X.columns.tolist()
    data = pd.DataFrame(data, columns=features)
    partition_tree = shap.utils.partition_tree(data)
    partition_masker = shap.maskers.Partition(data, clustering=partition_tree)
    partition_masker.feature_names = features
    partition_explainer = shap.explainers.PartitionExplainer(model.predict, partition_masker)
    binary_values = partition_explainer(data)

    hierarchy_binary = create_partition_hierarchy(partition_tree, features)

    coalition_masker = shap.maskers.Partition(data)
    partition_explainer_b = shap.CoalitionExplainer(model.predict, coalition_masker, partition_tree=hierarchy_binary)  # type: ignore[arg-type]
    binary_winter_values = partition_explainer_b(data)

    assert np.allclose(binary_values.values, binary_winter_values.values)  # type: ignore[union-attr]
    return binary_values


def test_coalition_uses_explainer_feature_names():
    """Feature names given to the explainer are used when the masker has none."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))

    def f(x):
        return x[:, 0] + 2 * x[:, 1] * x[:, 2] - x[:, 3]

    names = ["a", "b", "c", "d"]
    masker = shap.maskers.Partition(X)
    explainer = shap.CoalitionExplainer(f, masker, feature_names=names, partition_tree={n: n for n in names})
    winter_values = explainer(X[:5])

    exact_values = shap.ExactExplainer(f, shap.maskers.Partition(X))(X[:5])
    assert list(winter_values.feature_names) == names
    assert np.allclose(winter_values.values, exact_values.values)

    grouped = shap.CoalitionExplainer(
        f, shap.maskers.Partition(X), feature_names=names, partition_tree={"G1": ["a", "b"], "G2": ["c", "d"]}
    )
    grouped_values = grouped(X[:5])
    assert np.allclose(grouped_values.values.sum(1) + grouped_values.base_values, f(X[:5]))

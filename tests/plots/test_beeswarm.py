import matplotlib.pyplot as plt
import numpy as np
import pytest

import shap
from shap.plots.colors import (
    blue_rgb,
    gray_rgb,
    light_blue_rgb,
    light_red_rgb,
    red_blue,
    red_blue_circle,
    red_blue_no_bounds,
    red_blue_transparent,
    red_rgb,
    red_transparent_blue,
    red_white_blue,
    transparent_blue,
    transparent_red,
)
from shap.utils._exceptions import DimensionError


@pytest.fixture(
    params=[
        blue_rgb,
        gray_rgb,
        light_blue_rgb,
        light_red_rgb,
        red_blue,
        red_blue_circle,
        red_blue_no_bounds,
        red_blue_transparent,
        red_rgb,
        red_transparent_blue,
        red_white_blue,
        transparent_blue,
        transparent_red,
    ]
)
def color(request):
    return request.param


def test_beeswarm_input_is_explanation():
    """Checks an error is raised if a non-Explanation object is passed as input."""
    with pytest.raises(
        TypeError,
        match="beeswarm plot requires an `Explanation` object",
    ):
        _ = shap.plots.beeswarm(np.random.randn(20, 5), show=False)  # type: ignore


def test_beeswarm_wrong_features_shape():
    """Checks that DimensionError is raised if the features data matrix
    has an incompatible shape with the shap_values matrix.
    """
    rs = np.random.RandomState(42)

    emsg = (
        "The shape of the shap_values matrix does not match the shape of "
        "the provided data matrix. Perhaps the extra column"
    )
    with pytest.raises(DimensionError, match=emsg):
        expln = shap.Explanation(
            values=rs.randn(20, 5),
            data=rs.randn(20, 4),
        )
        shap.plots.beeswarm(expln, show=False)

    emsg = "The shape of the shap_values matrix does not match the shape of the provided data matrix."
    with pytest.raises(DimensionError, match=emsg):
        expln = shap.Explanation(
            values=rs.randn(20, 5),
            data=rs.randn(20, 1),
        )
        shap.plots.beeswarm(expln, show=False)


@pytest.mark.mpl_image_compare
def test_beeswarm(explainer):
    """Check a beeswarm chart renders correctly with shap_values as an Explanation
    object (default settings).
    """
    fig = plt.figure()
    shap_values = explainer(explainer.data)
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    return fig


@pytest.mark.mpl_image_compare
def test_beeswarm_no_group_remaining(explainer):
    """Beeswarm with group_remaining_features=False."""
    fig = plt.figure()
    shap_values = explainer(explainer.data)
    shap.plots.beeswarm(shap_values, show=False, group_remaining_features=False)
    plt.tight_layout()
    return fig


def test_beeswarm_basic_explanation_works():
    # GH 3901
    explanation = shap.Explanation([[1.0, 2.0, 3.0]])
    shap.plots.beeswarm(explanation, show=False)


def test_beeswarm_works_with_colors(color):
    # GH 3901
    explanation = shap.Explanation([[1.0, 2.0, 3.0]])
    shap.plots.beeswarm(explanation, show=False, color_bar=True, color=color)


def test_beeswarm_colors_values_with_data(color):
    np.random.seed(42)

    explanation = shap.Explanation(
        values=np.random.randn(100, 5),
        data=np.array([["cat"] * 5] * 100),
    )
    shap.plots.beeswarm(explanation, show=False, color_bar=True, color=color)


def test_beeswarm_with_clustering():
    """Beeswarm should accept a partition tree passed through the clustering argument (GH 2279)."""
    rs = np.random.RandomState(0)
    data = rs.randn(50, 5)
    explanation = shap.Explanation(rs.randn(50, 5), data=data, feature_names=list("abcde"))
    clustering = shap.utils.hclust(data, metric="correlation")

    shap.plots.beeswarm(explanation, clustering=clustering, show=False)

    labels = [t.get_text() for t in plt.gca().get_yticklabels()]
    assert sorted(labels) == list("abcde")
    plt.close("all")


def test_beeswarm_with_clustering_merges_features():
    """Merged clusters should be labelled together, and every row should keep its own feature values for coloring."""
    rs = np.random.RandomState(0)
    values = rs.randn(50, 4) * np.array([4.0, 3.0, 2.0, 1.0])
    # each feature has a constant value equal to its index, so the color values show which column was used
    data = np.tile(np.arange(4.0), (50, 1))
    explanation = shap.Explanation(values, data=data, feature_names=list("abcd"))
    # features b and c are clustered tightly together
    clustering = np.array([[1, 2, 0.1, 2], [0, 4, 0.9, 3], [3, 5, 0.95, 4]], dtype=float)

    shap.plots.beeswarm(explanation, clustering=clustering, cluster_threshold=0.5, max_display=3, show=False)

    ax = plt.gca()
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["d", "b + c", "a"]

    row_colors = {}
    for collection in ax.collections:
        offsets = collection.get_offsets()
        if len(offsets) > 0:
            row = int(np.round(offsets[:, 1].mean()))
            row_colors[labels[row]] = np.unique(collection.get_array())
    np.testing.assert_array_equal(row_colors["a"], [0.0])
    np.testing.assert_array_equal(row_colors["b + c"], [1.0])
    np.testing.assert_array_equal(row_colors["d"], [3.0])
    plt.close("all")

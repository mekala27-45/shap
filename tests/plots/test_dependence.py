import numpy as np
import pytest

import shap

# The following tests use shap.dependence_plot,
# which currently points to shap.plots._scatter.dependence_legacy


def test_random_dependence():
    """Make sure a dependence plot does not crash."""
    shap.dependence_plot(0, np.random.randn(20, 5), np.random.randn(20, 5), show=False)


def test_random_dependence_no_interaction():
    """Make sure a dependence plot does not crash when we are not showing interactions."""
    shap.dependence_plot(0, np.random.randn(20, 5), np.random.randn(20, 5), show=False, interaction_index=None)


def test_dependence_use_line_collection_bug():
    """Make sure a dependence plot does not crash."""
    # GH 3368
    sklearn = pytest.importorskip("sklearn")

    X, y = shap.datasets.california(n_points=10)

    X2 = shap.utils.sample(X, 2)

    model = sklearn.linear_model.LinearRegression()
    model.fit(X, y)

    explainer = shap.Explainer(model.predict, X2)
    shap_values = explainer(X2)
    shap.partial_dependence_plot(
        "MedInc",
        model.predict,
        X2,
        model_expected_value=True,
        feature_expected_value=True,
        ice=False,
        shap_values=shap_values[:1, :],  # type: ignore[call-overload]
        show=False,
    )


@pytest.mark.parametrize("pick_row", [np.argmin, np.argmax])
def test_partial_dependence_stem_color_follows_shap_value_sign(pick_row):
    """The stem for a SHAP value is red when the value is positive and blue when it is negative.

    The color used to follow the partial dependence curve instead of the SHAP value.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from shap.plots.colors import blue_rgb, red_rgb

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))

    def model(x):
        # the partial dependence curve for feature 0 is positive over the whole data range
        return 2 * x[:, 0] + 20.0

    shap_values = shap.Explainer(model, X)(X)
    row = int(pick_row(shap_values.values[:, 0]))
    shap_value = shap_values.values[row, 0]

    _, ax = shap.plots.partial_dependence(
        0,
        model,
        X,
        ice=False,
        model_expected_value=True,
        shap_values=shap_values[row : row + 1, :],
        show=False,
    )
    stem = next(c for c in ax.containers if type(c).__name__ == "StemContainer")
    edgecolors = stem.stemlines.get_edgecolors()
    plt.close("all")

    expected = to_rgba(red_rgb if shap_value > 0 else blue_rgb)
    assert len(edgecolors) == 1
    np.testing.assert_allclose(edgecolors[0], expected)

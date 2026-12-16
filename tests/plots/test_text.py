import re
from unittest import mock

import numpy as np

import shap
from shap.plots import _text


def test_text_plot_rgba_css_uses_plain_floats():
    """Regression: NumPy 2 scalars must not appear in CSS (see GH #4146)."""
    test_values = np.array([[1.0, -0.5], [0.2, 0.1]])
    test_base_values = np.array([0.0, 0.0])
    test_data = np.array(["a", "b"], dtype="<U1")
    exp = shap.Explanation(
        values=test_values,
        base_values=test_base_values,
        data=test_data,
        output_names=["x", "y"],
    )
    html = shap.plots.text(exp[:, 0], display=False)
    assert "np.float64" not in html
    assert "np.int" not in html
    assert re.search(
        r"rgba\(\s*[0-9.]+\s*,\s*[0-9.]+\s*,\s*[0-9.]+\s*,\s*[0-9.]+\s*\)",
        html,
    )


def test_single_text_to_text():
    """Just make sure the test_plot function doesn't crash."""
    test_values = np.array([[10.61284012, 3.28389317], [-3.77245945, 10.76889759], [0.0, 0.0]])

    test_base_values = np.array([-6.12535715, -12.87049389])

    test_data = np.array(["▁Hello ", "▁world ", " "], dtype="<U7")

    test_output_names = np.array(["▁Hola", "▁mundo"], dtype="<U6")

    test_clustering = np.array([[0.0, 1.0, 12.0, 2.0], [3.0, 2.0, 13.0, 3.0]])

    test_hierarchical_values = np.array(
        [[13.91739416, 7.09603131], [-0.4679054, 14.58103573], [0.0, 0.0], [-6.60910809, -7.62427628], [0.0, 0.0]]
    )

    shap_values_test = shap.Explanation(
        values=[test_values],
        base_values=[test_base_values],
        data=[test_data],
        output_names=test_output_names,
        feature_names=test_base_values,
        clustering=[test_clustering],
        hierarchical_values=[test_hierarchical_values],
    )
    shap.plots.text(shap_values_test)


def _multi_row_text_explanation():
    return shap.Explanation(
        values=np.array([[0.5, -0.25, 0.1], [0.2, 0.3, -0.4]]),
        base_values=np.array([0.0, 0.1]),
        data=np.array([["a ", "b ", "c"], ["d ", "e ", "f"]], dtype=object),
    )


def _row_bounds(exp, **kwargs):
    """Return the xmin, xmax and cmax that the text plot passes on for each row."""
    with mock.patch.object(_text, "text", wraps=_text.text) as spy:
        _text.text(exp, display=False, **kwargs)
    # the first call is the outer call, the rest are one call per row
    return [(c.kwargs["xmin"], c.kwargs["xmax"], c.kwargs["cmax"]) for c in spy.call_args_list[1:]]


def test_text_multi_row_respects_given_bounds():
    """User given xmin, xmax and cmax must reach every row of a multi row text plot."""
    bounds = _row_bounds(_multi_row_text_explanation(), xmin=-5.0, xmax=5.0, cmax=10.0)
    assert bounds == [(-5.0, 5.0, 10.0), (-5.0, 5.0, 10.0)]


def test_text_multi_row_fills_only_missing_bounds():
    """Bounds that are not given are still computed and shared across the rows."""
    exp = _multi_row_text_explanation()
    computed = _row_bounds(exp)
    assert len(computed) == 2
    assert computed[0] == computed[1]
    xmin, xmax, _ = computed[0]

    bounds = _row_bounds(exp, cmax=10.0)
    assert bounds == [(xmin, xmax, 10.0), (xmin, xmax, 10.0)]

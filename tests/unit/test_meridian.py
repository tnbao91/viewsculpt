"""Independent analytic illumination checks without ground-truth depth inputs."""

import numpy as np
import pytest

from viewsculpt.geometry.meridian import center_of_opening, project, trace


def image(cx, cy, flat):
    y, x = np.indices((144, 144))
    r = np.hypot(x - cx, y - cy)
    slope = np.where((r > flat) & (r < 45), 1.2, 0.0)
    n = np.stack(
        [
            slope * (cx - x) / np.maximum(1, r),
            slope * (y - cy) / np.maximum(1, r),
            np.ones_like(r),
        ],
        axis=-1,
    )
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    lit = np.array([72.0, -52.0, 108.0, 64.0])
    dark = np.array([0.0, 0.0, 12.0, 64.0])
    return np.maximum(n @ lit[:3] + lit[3], n @ dark[:3] + dark[3]), lit, dark


@pytest.mark.parametrize("flat", [12, 20, 28])
def test_integrated_depth(flat):
    g, lit, dark = image(71.5, 71.5, flat)
    r, z, loss = trace(g, 71.5, 71.5, 60, lit, dark)
    assert abs(-z[0] - (45 - flat) * 1.2) < 1.2
    assert np.ptp(z[r < flat - 1]) < 0.1 and loss < 1


def test_shifted_opening():
    g, _, _ = image(77, 68, 20)
    np.testing.assert_allclose(
        center_of_opening(g, 71.5, 71.5, 60), [77, 68], atol=0.45
    )


def test_vertical_discontinuity_is_not_a_slope():
    g, lit, dark = image(71.5, 71.5, 44)
    with pytest.raises(ValueError, match="coherent"):
        trace(g, 71.5, 71.5, 60, lit, dark)


def test_signed_area_repair_pins_stationary_points():
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    d = project(v, np.array([[0, 1, 2]]), np.array([0.0, 0, 1.2]))
    np.testing.assert_allclose(d, [0, 0, 0.7])

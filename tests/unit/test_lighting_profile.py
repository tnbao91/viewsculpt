"""Independent analytic cylinder sections under oblique light."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from viewsculpt.geometry.lighting_profile import profile
from viewsculpt.inputs.images import View


def fixture(sign, blur=0):
    views = []
    for name in ["front", "back", "left", "right"]:
        rgb = np.zeros((96, 96, 3), np.uint8)
        mask = np.zeros((96, 96), bool)
        for lo in (9, 55):
            x = np.arange(30) + 0.5
            center = np.where(x < 18, 9, 21) if sign == 1 else np.where(x < 12, 9, 21)
            u = (x - center) / 9 if sign else (x - 15) / 15
            values = 60 + 165 * np.maximum(0, -0.45 * u + 0.81 * np.sqrt(1 - u * u))
            if blur:
                values = gaussian_filter1d(values, blur)
            rgb[:, lo : lo + 30] = values[:, None]
            mask[:, lo : lo + 30] = True
        views.append(View(name, rgb, mask))
    return views


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("blur", [0, 1])
def test_two_orders(sign, blur):
    w, s, gaps = profile(fixture(sign, blur), 10, 80)
    assert s == sign and abs(w - 18) <= 1
    assert len(gaps) == 8


def test_single_and_contradictory():
    with pytest.raises(ValueError):
        profile(fixture(0), 10, 80)
    with pytest.raises(ValueError):
        profile(fixture(1)[:2] + fixture(-1)[2:], 10, 80)
    views = fixture(1)
    views[0].rgb[:] = 192
    with pytest.raises(ValueError, match="unlit"):
        profile(views, 10, 80)

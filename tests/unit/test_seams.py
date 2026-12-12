"""Depth ordering from overlapping round supports."""

import numpy as np
import pytest

from viewsculpt.inputs.images import View
from viewsculpt.refinement.seams import pair, split


def bands(signs):
    out = []
    for name, sign in zip(["front", "right", "back", "left"], signs):
        m = np.zeros((96, 96), bool)
        rgb = np.zeros((96, 96, 3), np.uint8)
        for left in [10, 56]:
            m[12:88, left : left + 28] = True
            rgb[:, left : left + 14 + sign * 2] = 128
            rgb[:, left + 14 + sign * 2 : left + 28] = 36
        out.append(View(name, rgb, m))
    return out


@pytest.mark.parametrize("sign", [1, -1])
def test_spatial_order_ignores_brightness_direction(sign):
    vs = bands([sign] * 4)
    for v in vs[::2]:
        v.rgb = 255 - v.rgb
    width, orientation, _ = split(vs, 10, 76)
    assert width == 16 and orientation == sign
    x = np.array([10, 22, 66, 78])
    order = pair(x, x, orientation)
    assert order.tolist() == ([2, 0, 3, 1] if sign == 1 else [1, 3, 0, 2])


def test_ambiguous_order_abstains():
    for votes in ([1, 1, -1, 1], [0, 0, 0, 0]):
        with pytest.raises(ValueError, match="Ambiguous"):
            split(bands(votes), 10, 76)
    vs = bands([1] * 4)
    vs[1].rgb[:] = 34
    with pytest.raises(ValueError, match="Weak"):
        split(vs, 10, 76)

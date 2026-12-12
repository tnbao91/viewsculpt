import numpy as np

from viewsculpt.geometry.underframe import boundary, exposed
from viewsculpt.inputs.images import View


def material_view():
    image = np.zeros((128, 128, 3), np.uint8)
    image[:74] = [180, 42, 6]
    image[74:] = [70, 50, 21]
    return View("front", image, np.ones((128, 128), bool))


def test_underside_evidence():
    v = material_view()
    assert boundary(v, 58, 88, 64, 100) == 73.5
    assert not exposed(v, 64, 100, 73.5, 88)
    v.rgb[80:82] = [22, 15, 7]
    v.rgb[82:88] = [59, 43, 18]
    assert exposed(v, 64, 100, 73.5, 88)
    v.mask[82:88] = False
    assert not exposed(v, 64, 100, 73.5, 88)


def test_dark_or_ambiguous_frame():
    v = material_view()
    assert boundary(v, 50, 68, 64, 100) is None
    assert boundary(v, 58, 88, 1, 100) is None
    assert boundary(v, 73, 75, 64, 100) is None
    v.rgb[74:] = [4, 3, 2]
    assert boundary(v, 58, 88, 64, 100) is None

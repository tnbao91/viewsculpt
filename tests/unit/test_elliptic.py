import numpy as np

from viewsculpt.geometry.elliptic import evidence, round_slices
from viewsculpt.inputs.images import View


def scene():
    y, x = np.indices((128, 128))
    mask = (abs(y - 63.5) < 48) & (abs(x - 63.5) < 24 - abs(y - 63.5) / 6)
    rgb = np.repeat(x[:, :, None], 3, axis=2).astype("uint8")
    top = np.hypot(y - 63.5, x - 63.5) < 24
    return [
        View(name, rgb.copy(), mask.copy())
        for name in ("front", "left", "back", "right")
    ] + [View("top", rgb.copy(), top)]


def test_disk_needs_corresponding_shaded_sides():
    views = scene()
    assert evidence(views) == 1
    views[0].rgb[:] = 123
    assert evidence(views) is None
    views = scene()
    views[-1].mask[64, 64] = False
    assert evidence(views) is None
    views = scene()
    views[2].depth = np.zeros((128, 128))
    assert evidence(views) is None


def test_disk_base_and_underside_projection():
    x, y, z = np.ogrid[-32:32, -32:32, -32:32]
    foot = (np.hypot(x, z) < 30) & (y < -24)
    box = (abs(x) < 14) & (abs(z) < 14) & (y < 26)
    field = np.where(foot | box, 1.0, -1.0).astype("f")
    original = field.copy()
    assert round_slices(field) > 0
    assert field[45, 32, 45] < 0
    for axis in range(3):
        np.testing.assert_array_equal(field.max(axis) > 0, original.max(axis) > 0)
    np.testing.assert_array_equal(field[:, :8], original[:, :8])
    square = np.where(box & (y > -30), 1.0, -1.0).astype("f")
    old = square.copy()
    assert round_slices(square) == 0
    np.testing.assert_array_equal(square, old)


def test_round_plinth_is_ambiguous_even_with_gradient_paint():
    views = scene()
    y, x = np.indices((128, 128))
    for v in views[:4]:
        v.mask[:] = (abs(y - 63.5) < 48) & (abs(x - 63.5) < np.where(y < 100, 15, 24))
    assert evidence(views) is None

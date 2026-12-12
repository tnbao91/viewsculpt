import numpy as np
import pytest

from viewsculpt.geometry.faceted import fit
from viewsculpt.geometry.paired_posts import carve
from viewsculpt.inputs.images import View


@pytest.mark.parametrize("sides", range(4, 13))
def test_rotated(sides):
    z, x = np.indices((160, 160)) - 79.5
    a = np.arange(sides) * 2 * np.pi / sides + 0.192
    mask = np.maximum.reduce([np.cos(t) * x + np.sin(t) * z for t in a]) < 53
    assert fit(mask)["sides"] == sides
    mask[80, 80] = False
    assert fit(mask) is None
    assert fit(x * x + z * z < 3600) is None
    assert fit((abs(x) < 58) & (abs(z) < 58)) is None


@pytest.mark.parametrize("bridge", [False, True])
def test_posts(bridge):
    space = np.zeros((128,) * 3, bool)
    space[18:110, 12:40, 23:40] = True
    for x in (27, 95):
        space[x : x + 6, 35:115, 26:32] = True
    space[14:114, 55:75, 42:102] = True
    space[20:108, 75:80, 26:101] = True
    for x in (17, 105):
        space[x : x + 6, 80:115, 89:95] = True
    if bridge:
        space[27:101, 64:68, 26:32] = True
    a, b, c = space.any(2).T, space.any(0), space.any(1).T
    views = []
    for name, mask in zip(
        ("front", "left", "back", "right", "top"), (a, b, a[:, ::-1], b[:, ::-1], c)
    ):
        rgb = np.full((128, 128, 3), [200, 20, 10], dtype=np.uint8)
        if name == "back":
            rgb[:, ::-1][space[:, :, 26].T] = [51, 45, 26]
        views.append(View(name, rgb, mask))
    hull = a.T[:, :, None] & b[None, :, :] & c.T[:, None, :]
    field = np.where(hull[:, ::-1, :], 1.0, -1.0).astype("f")
    report = {}
    carve(field, views, report)
    new = field[:, ::-1, :] > 0
    for axis in range(3):
        assert np.array_equal(new.any(axis), space.any(axis))
    assert new[64, 63, 28] == bridge
    assert new[28, 63, 28]
    assert new[28, 93, 92] == bridge
    if bridge:
        assert np.array_equal(hull, new)

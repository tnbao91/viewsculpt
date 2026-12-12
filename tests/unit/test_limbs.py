import numpy as np
import pytest
from scipy import ndimage as nd

from viewsculpt import View
from viewsculpt.fusion.limbs import rebuild, route


def sections(count):
    n = 96
    x, y, z = np.ogrid[:n, :n, :n]
    base = (abs(x - 47.5) < 34) & (abs(z - 47.5) < 43) & (y >= 60) & (y <= 74)
    solid = base.copy()
    for i, k in enumerate(np.linspace(12, 83, count).round()):
        solid |= (
            ((x - (22 if i % 2 == 0 else 73)) ** 2 + (z - k) ** 2 <= 9)
            & (y >= 15)
            & (y <= 62)
        )
    return cameras(solid)


def cameras(solid):
    views = []
    for name, a in [
        ("front", solid.transpose(1, 0, 2)[::-1, :, ::-1]),
        ("back", solid.transpose(1, 0, 2)[::-1, ::-1, :]),
        ("top", solid.transpose(2, 0, 1)[:, :, ::-1]),
        ("left", solid.transpose(1, 2, 0)[::-1]),
        ("right", solid.transpose(1, 2, 0)[::-1, ::-1, ::-1]),
    ]:
        views.append(View(name, None, a.any(2), depth=-np.argmax(a, 2).astype(float)))
    return solid, views


@pytest.mark.parametrize("count", [4, 6, 8])
def test_repeated_limbs(count):
    solid, views = sections(count)
    info = route(views)
    assert info["groups"] == [0, 1] * (count // 2)
    assert info["agreement"] == 1
    for j, v in enumerate(views):
        v.depth += j * 100
    assert route(views) == info
    hull = solid.any(0, keepdims=True) & solid.any(2, keepdims=True)
    field = np.where(hull, 3.0, -3.0).astype("f")
    assert nd.label(hull[:, 28])[1] == 2 * count
    rebuild(field, views, info)
    assert nd.label(field[:, 28] > 0)[1] == count
    assert nd.label(field > 0)[1] == 1
    assert min(info["coverage"].values()) > 0.95


def test_reject_ambiguous_or_uneven_tips():
    _, views = sections(4)
    for v in views:
        v.depth[:] = 0
    assert route(views) is None
    assert route(sections(5)[1]) is None


def test_reject_unstable_order():
    _, views = sections(4)
    for v in views:
        if v.name in ["left", "right"]:
            v.depth[::2] *= -1
    assert route(views) is None


def test_permuted_tips():
    x, y, z = np.ogrid[:96, :96, :96]
    solid = (abs(x - 48) < 42) & (abs(z - 48) < 42) & (y >= 60) & (y <= 74)
    tips = [(20, 35), (37, 72), (57, 19), (75, 55)]
    for i, j in tips:
        solid |= ((x - i) ** 2 + (z - j) ** 2 <= 9) & (y >= 15) & (y <= 62)
    _, views = cameras(solid)
    info = route(views)
    assert info["matching"] == "one_to_one"
    field = np.where(
        solid.any(0, keepdims=True) & solid.any(2, keepdims=True), 3.0, -3.0
    ).astype("f")
    rebuild(field, views, info)
    for i, _ in tips:
        for _, j in tips:
            assert bool(field[i, 28, j] > 0) == ((i, j) in tips)


def test_opposing_intensity(monkeypatch):
    from viewsculpt.fusion.limbs import shading_order

    monkeypatch.setattr(
        "viewsculpt.clay_math.pooled_light", lambda _: ([0, 60, 20, 0], None)
    )
    solid, views = sections(4)
    m = solid.any(0)
    w = solid.any(2).T.copy()
    rows = [(i, None) for i in range(16, 48)]
    for i, _ in rows:
        w[i] = False
        for k in (24 - i // 5, 71 + i // 5):
            w[i, k - 2 : k + 3] = True
    for v in views:
        v.normal = np.zeros((96, 96, 3))
        v.rgb = np.full((96, 96, 3), 100.0)
    assert shading_order(views, (1, 0, 2), 1, rows, m, w) is None
    left = next(v for v in views if v.name == "left")
    left.rgb += np.repeat([-5, 5, -5, 5], 24)[None, :, None]
    assert shading_order(views, (1, 0, 2), 1, rows, m, w)["groups"] == [0, 1, 0, 1]


def test_area_tiebreak_boundaries():
    from types import SimpleNamespace

    from viewsculpt.fusion.limbs import prefer_sparse

    _, views = sections(4)

    def shape(size, hide=False):
        return SimpleNamespace(
            vertices=np.eye(3) * size,
            faces=[[0, 1, 2]],
            render=lambda name, n: (
                np.where(
                    next(v.mask for v in views if v.name == name) & (not hide),
                    1.0,
                    np.nan,
                ),
            ),
        )

    pixels = sum(v.mask.sum() for v in views)
    assert prefer_sparse(shape(2), shape(1), views, 0.49 * pixels)["accepted"]
    assert not prefer_sparse(shape(2), shape(1), views, 0.5 * pixels)["accepted"]
    assert not prefer_sparse(shape(2), shape(2), views, 0)["accepted"]
    assert not prefer_sparse(shape(2), shape(1, True), views, 0)["accepted"]

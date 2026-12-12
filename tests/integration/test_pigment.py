import json

import numpy as np
import pytest
from research_geometry import reconstruct
from scipy import ndimage as nd

from viewsculpt import View, clay, pigment


def fixture(soft=False):
    a = np.zeros((64, 64))
    a[18:42, 20:47] = 1
    if soft:
        a = nd.gaussian_filter(a, 0.8)
    shade = np.broadcast_to(np.arange(100, 164), (64, 64))
    rgb = shade[:, :, None] * (1 - a[:, :, None] * [0.25, 0.7, 0.6])
    return View("front", np.rint(rgb).astype("uint8"), np.ones((64, 64), bool)), shade


@pytest.mark.parametrize("soft", [True, False])
def test_recover_gradient(soft):
    v, shade = fixture(soft)
    old = v.rgb.copy()
    [o], r = pigment.separate([v])
    assert r["changed"] > 500
    assert abs(o.rgb.astype(float) - shade[:, :, None]).mean() < 1
    assert np.array_equal(v.rgb, old) and v.mask is o.mask
    json.dumps(r, allow_nan=False)


def test_gray_and_unsupported():
    v, _ = fixture()
    v.rgb[:] = v.rgb.mean(2, keepdims=True)
    [o], report = pigment.separate([v])
    assert o is v and not report["changed"]
    with pytest.raises(ValueError, match="clay"):
        reconstruct([v], size=64, separate_paint=True)
    v.rgb = v.rgb.astype(float)
    v.rgb[0, 0] = np.nan
    with pytest.raises(ValueError, match="RGB"):
        pigment.separate([v])


def test_respect_maps_and_color_source(monkeypatch):
    import viewsculpt

    a, _ = fixture()
    views = [
        View(k, a.rgb, a.mask, np.ones_like(a.rgb), np.zeros_like(a.mask))
        for k in ["front", "back", "left", "right", "top"]
    ]

    def choose(vs, build):
        assert [v.name for v in vs] == ["front", "left", "back", "right", "top"]
        for v in vs:
            original = next(o for o in views if o.name == v.name)
            assert v.normal is original.normal and v.depth is original.depth
            assert not np.array_equal(v.rgb, original.rgb)
        return np.eye(3), np.array([[0, 1, 2]]), [dict(cost=1, step=0)], {}

    def paint(v, f, vs):
        assert all(np.array_equal(x.rgb, a.rgb) for x in vs)
        return np.tile(a.rgb[30, 30], (3, 1))

    monkeypatch.setattr(clay, "choose", choose)
    monkeypatch.setattr(viewsculpt, "paint", paint)
    r = reconstruct(
        views,
        size=64,
        fusion="clay",
        aligned=True,
        separate_paint=True,
        color=True,
        model=None,
    )
    assert r.report["paint_separation"]["changed"] > 0
    assert np.array_equal(r.mesh.colors[0], a.rgb[30, 30])


@pytest.mark.parametrize("mark", [True, False])
def test_relative_color(monkeypatch, mark):
    a, _ = fixture()
    if not mark:
        a.rgb[:] = 150
    vs = [
        View(k, a.rgb, a.mask, np.ones_like(a.rgb), np.ones_like(a.mask))
        for k in ("front", "left", "right", "back", "top")
    ]
    monkeypatch.setattr(
        clay,
        "choose",
        lambda *_: (np.eye(3), np.array([[0, 1, 2]]), [dict(cost=0, step=0)], {}),
    )
    import viewsculpt

    monkeypatch.setattr(
        viewsculpt,
        "paint",
        lambda v, f, sources: np.tile(sources[0].rgb[30, 30], (3, 1)),
    )
    r = reconstruct(
        vs, size=64, aligned=True, model=None, fusion="clay", relative_color=True
    )
    assert r.report["relative_color"]["applied"] == mark and r.report["color"]
    expected = np.array([0.75, 0.3, 0.4]) * 180 if mark else [150] * 3
    assert np.allclose(r.mesh.colors[0], expected, atol=2)

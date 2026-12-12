from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh
from viewsculpt.images import View


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    for mod in ("igl.predicates", "pymeshlab", "manifold3d"):
        pytest.importorskip(mod)
    import relief_build

    return relief_build


@pytest.mark.parametrize(
    "change,expected", [(None, 1), ((1, 4), 0), ((7, 3), 0), ((3, 4), 0)]
)
def test_pair_consistency(api, change, expected):
    p = np.array([60.0, 49, 5, 7, 4, 0, 0, 35])
    q = p.copy()
    q[0] += 28
    if change:
        idx, amount = change
        q[idx] += amount
    stats = np.array([1, 0.98, 12, 12, 0.97])
    assert len(api.pairs([(p, stats, []), (q, stats, [])])) == expected
    assert not api.pairs([(p, stats, [])])


def test_contour_fit(api):
    p = np.array([-8.0, 14, 5, 35, 30, 28])
    t = trimesh.creation.icosphere(subdivisions=4)
    m = Mesh((t.vertices * p[3:] + p[:3]) / 96, t.faces)
    views = [
        View(name, None, np.isfinite(m.render(name, 192)[0]))
        for name in ["front", "left", "right", "top", "back"]
    ]
    seed = p + np.array([0.35, 0.4, -0.32, -0.25, 0.5, 0.3])
    assert np.max(abs(api.contours(views, seed) - p)) < 0.2


def test_contrast_guard(api):
    p = np.array([0.0, 0, 0, 40, 40, 40])
    t = trimesh.creation.icosphere(subdivisions=3, radius=40 / 96)
    m = Mesh(t.vertices, t.faces)
    rgb = np.full((192, 192, 3), 100.0)
    view = View("front", rgb, np.isfinite(m.render("front", 192)[0]))
    light = {"front": [np.array([0, 0, 0, 100]), np.array([0, 0, 0, 80])]}
    assert api.diagnose(m, [view], light, p) == 0
    rgb[88:94, 95:100] = 170
    rgb[96:98, 104:108] = 170
    assert api.diagnose(m, [view], light, p) == 30


def test_compact_detail_multiview(api):
    from relief_extra import extra
    from relief_polish import draw, geom, project

    head = np.array([0.0, 0.0, 0.0, 37.0, 35.0, 34.0])
    cheeks = [np.array([95.5 + i * 6, 95.5, 8, 6, 5, 0, 0, 34.0]) for i in (-1, 1)]
    bump = np.array([95.5, 92.5, 4, 3, 3, 0, 0, 39.0])
    lights = {}

    def views(parts):
        result = []
        y, x = np.indices((192, 192))
        for name in ["front", "left", "back", "right", "top"]:
            view = View(name, None, None)
            lights[name] = [np.array([-60, 64, 90, 80]), np.array([0, 0, 16, 80])]
            depth = np.full(x.shape, -np.inf)
            gray = np.zeros_like(depth)
            for p in [head, *parts]:
                t, d, g = draw(x, y, *project(*geom(p), view.R, 192), lights[name])
                hit = (t > 0) & (d > depth)
                depth[hit] = d[hit]
                gray[hit] = g[hit]
            view.mask = np.isfinite(depth)
            view.rgb = np.repeat(gray[:, :, None], 3, axis=2)
            result.append(view)
        return result

    assert extra(head, cheeks, views(cheeks), lights) is None
    q = extra(head, cheeks, views([*cheeks, bump]), lights)
    assert q is not None
    np.testing.assert_allclose(q, bump, atol=0.35)

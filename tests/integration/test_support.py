import numpy as np
import pytest
import trimesh
from research_geometry import reconstruct

from viewsculpt import View


def sphere(n=64):
    y, x = np.indices((n, n))
    a, b = x - (n - 1) / 2, (n - 1) / 2 - y
    r = n * 0.35
    d = r**2 - a * a - b * b
    mask = d > 0
    z = np.sqrt(np.maximum(d, 0))
    normal = np.stack([a, b, z], axis=2) / r
    gray = 80 + 130 * np.maximum(normal @ np.array([0.45, 0.6, 0.66]), 0)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    return [
        View(k, rgb.copy(), mask.copy(), normal.copy(), z.copy())
        for k in ("front", "left", "back", "right", "top")
    ]


def test_require_calibration():
    views = sphere()
    for opts in [
        dict(aligned=False),
        dict(aligned=True, carve=0.5),
        dict(aligned=True, thickness=1.4),
    ]:
        with pytest.raises(ValueError):
            reconstruct(views, size=64, model=None, fusion="support", **opts)
    with pytest.raises(ValueError, match="aligned"):
        reconstruct(views[:-1], size=64, model=None, aligned=True, fusion="clay")
    views[-1].depth = None
    with pytest.raises(ValueError, match="depth and normals"):
        reconstruct(views, size=64, aligned=True, model=None, fusion="support")


@pytest.mark.parametrize("mode", ["support", "clay"])
def test_sphere_support(mode):
    if mode == "clay":
        pytest.importorskip("igl.predicates")
    views = sphere()
    out = reconstruct(views, aligned=True, size=64, model=None, steps=1, fusion=mode)
    assert out.report["fusion"] == mode
    if mode == "clay":
        assert len(out.report["clay"]["trials"]) == 4
        options = out.report["comparison"]
        assert set(options) == {"standard", "support"}
        assert out.report["initialization"] == min(
            options, key=lambda k: options[k].get("error", float("inf"))
        )
        assert out.report["surface"]["checks"][-1]["pairs"] == 0
    t = trimesh.Trimesh(out.mesh.vertices, out.mesh.faces, process=False)
    assert t.is_volume and t.body_count == 1
    z = out.mesh.render(37, 64)[0]
    assert (
        np.mean(
            abs(
                z[views[0].mask & np.isfinite(z)]
                - views[0].depth[views[0].mask & np.isfinite(z)]
            )
        )
        < 1.4
    )
    assert np.mean(np.isfinite(z) == views[0].mask) > 0.97


def test_clay_fallback(monkeypatch):
    from viewsculpt import clay

    obj = trimesh.creation.icosphere(subdivisions=1)

    def build(mode):
        if mode == "support":
            raise ValueError("invalid mesh")
        return obj.vertices * 32, obj.faces, [], {}

    monkeypatch.setattr(
        clay, "select", lambda mesh, views: (mesh.vertices, dict(selected=0))
    )
    monkeypatch.setattr(clay, "measure", lambda mesh, views: 15.0)
    _, _, _, report = clay.choose(sphere(), build)
    assert report["comparison"]["support"] == dict(reason="invalid mesh")
    assert report["initialization"] == "standard"

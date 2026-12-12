"""Small CPU regressions for adaptive subdivision and painted-surface screening."""

from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, prepare


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import micro_surface
    import polish_clay

    return micro_surface, polish_clay


@pytest.mark.parametrize("selection", ["none", "vertex", "patch", "all"])
def test_conforming_subdivision(tools, selection):
    micro, _ = tools
    src = trimesh.creation.icosphere(subdivisions=2, radius=0.75)
    obj = Mesh(src.vertices.copy(), src.faces.copy())
    m = np.zeros(len(obj.vertices), bool)
    if selection == "vertex":
        m[3] = True
    if selection == "patch":
        m = obj.vertices[:, 0] > 0.2
    if selection == "all":
        m[:] = True
    out = micro.divide(obj, m)
    tm = trimesh.Trimesh(out.vertices, out.faces, process=False)
    assert tm.is_volume and tm.euler_number == src.euler_number
    assert tm.volume == pytest.approx(src.volume, abs=1e-9)
    assert tm.area == pytest.approx(src.area, abs=1e-9)
    assert np.all(tm.area_faces > 0)
    if selection == "all":
        assert len(out.faces) == 4 * len(obj.faces)


def test_stripe_control(tools):
    _, clay = tools
    src = trimesh.creation.icosphere(subdivisions=3, radius=0.74)
    base = Mesh(src.vertices.copy(), src.faces.copy())
    z, n = base.render(size=96)
    value = 78 + 120 * np.maximum(0, n @ np.array([-0.48, 0.45, 0.73]))
    value[41:48] *= 0.4
    rgb = np.dstack([value] * 3 + [np.isfinite(z) * 255]).astype("uint8")
    obj, report = clay.refine_candidate(base, prepare(rgb, 96, aligned=True))
    assert not report["applied"] and obj is base
    assert report["views"]["front"]["reason"] == "contrast on low-curvature surface"


def test_constant_view(tools):
    _, clay = tools
    src = trimesh.creation.icosphere(subdivisions=2, radius=0.7)
    base = Mesh(src.vertices.copy(), src.faces.copy())
    z, _ = base.render(size=96)
    image = np.full((96, 96, 4), 135, "uint8")
    image[:, :, 3] = np.isfinite(z) * 255
    obj, report = clay.refine_candidate(base, prepare(image, 96, aligned=True))
    assert not report["applied"] and obj is base
    assert report["views"]["front"]["reason"] == "insufficient shading"


def test_fitted_faces(tools):
    micro, _ = tools
    src = trimesh.creation.icosphere(subdivisions=2, radius=0.72)
    base = Mesh(src.vertices.copy(), src.faces.copy())
    z, n = base.render(size=96)
    value = 75 + 120 * np.maximum(0, n @ np.array([-0.48, 0.45, 0.73]))
    value[42:47] -= 15
    rgb = np.dstack([value] * 3 + [np.isfinite(z) * 255]).astype("uint8")
    views = prepare(rgb, 96, aligned=True)
    obj = micro.solve(base, views, steps=2, bending=520, directional=True)
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    assert np.isfinite(obj.vertices).all() and tm.is_volume
    assert not np.allclose(obj.vertices, base.vertices)
    assert np.all((src.face_normals * tm.face_normals).sum(1) > 0)

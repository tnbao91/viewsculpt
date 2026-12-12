from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))


@pytest.mark.parametrize(
    "axis,step,sign", [(0, 2, 1), (0, -2, -1), (1, 2, -1), (1, -2, 1)]
)
def test_screen_direction(axis, step, sign):
    from edge_force import boundary, distance

    ids = np.full((24, 24), -1, dtype=np.int32)
    ids[5:19, 5:19] = 0
    bary = np.full((24, 24, 3), 1 / 3)
    f = np.array([[0, 1, 2]])

    def force(mask):
        return boundary(ids, bary, f, distance(mask), 4)

    np.testing.assert_array_equal(force(ids >= 0), 0)
    g = force(np.roll(ids >= 0, step, axis=axis))
    assert g[:, 1 - axis].sum() * sign > 0
    np.testing.assert_allclose(g[:, axis].sum(), 0, atol=1e-9)
    np.testing.assert_array_equal(g[:, 2], 0)
    np.testing.assert_array_equal(g[3], 0)


def test_fragment_guard():
    pytest.importorskip("igl.predicates")
    pytest.importorskip("pymeshlab")
    from transfer_clean import clean

    src = trimesh.creation.box()

    def make(size):
        p = trimesh.creation.box(extents=size)
        p.apply_translation([0.75, 0, 0])
        t = trimesh.util.concatenate([src, p])
        m = Mesh(t.vertices, t.faces)
        view = SimpleNamespace(
            name="front", mask=np.isfinite(m.render("front", 192)[0])
        )
        return m, [view]

    with pytest.raises(ValueError, match="Significant"):
        clean(*make([0.2, 0.2, 0.2]))
    with pytest.raises(ValueError, match="Visible"):
        clean(*make([0.16, 0.16, 0.01]))
    _, log = clean(*make([0.025, 0.025, 0.025]))
    assert 0 < log["removed_fraction"] < 0.0005


def test_nonuniform_mobile(bench):
    from fixtures import photo
    from inverse import optimize

    from viewsculpt import prepare

    t = trimesh.creation.icosphere(subdivisions=2, radius=0.65)
    m = Mesh(t.vertices, t.faces)
    target = Mesh(t.vertices + [0.045, 0.01, 0], t.faces)
    views = prepare({"front": photo(*target.render("front", 96))}, 96, aligned=True)
    locked = m.vertices[:, 0] < 0
    result = optimize(m, views, steps=2, mobility=~locked, edge_weight=550)
    np.testing.assert_allclose(result.vertices[locked], m.vertices[locked], atol=1e-10)
    assert np.linalg.norm(result.vertices[~locked] - m.vertices[~locked]) > 1e-3


def test_preserve_true_opening(tmp_path):
    pytest.importorskip("igl.predicates")
    pytest.importorskip("pymeshlab")
    pytest.importorskip("manifold3d")
    import json

    from body_build import build, verify

    ring = trimesh.creation.torus(major_radius=0.55, minor_radius=0.13)
    src = Mesh(ring.vertices, ring.faces)
    assert verify(src, 0)["euler"] == 0
    with pytest.raises(ValueError):
        verify(src, 2)
    path = tmp_path / "ring.glb"
    src.save(path)
    build(path, {}, tmp_path / "report")
    report = json.loads((tmp_path / "report/report.json").read_text())
    assert report["status"].startswith("skipped: unsupported topology")
    assert not (tmp_path / "report/body.glb").exists()


def test_nested_scattered_noise():
    from part_fit import dome, nested

    light = [np.array([-50, 58, 78, 90]), np.array([0, 0, 10, 90])]
    y, x = np.indices((64, 64))
    parent = np.array([32, 32, 10, 10, 8, 0, 0, 15.0])
    _, gray, _ = dome(x, y, parent[:7], light)
    gray[28:30, 28:30] += 28
    gray[34:36, 35:37] += 31
    view = SimpleNamespace(rgb=np.repeat(gray[:, :, None], 3, axis=2))
    assert nested(parent, view, light) is None


def test_exposure_tie_guard(monkeypatch):
    import edge_exposure

    monkeypatch.setattr(edge_exposure, "exposure", lambda m, *_: m)
    options = [
        ("raw", 0, 150),
        ("low", 0.62, 100),
        ("visible", 0.9, 100.8),
        ("far", 1.0, 102),
    ]

    def best(rows, extras):
        return edge_exposure.select(rows, [], [], [], extras)[0][0]

    assert best(options, []) == "low"
    assert best(options, [1]) == "visible"
    assert best([("raw", 0, 99), *options[1:]], [1]) == "raw"

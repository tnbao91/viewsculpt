from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import warp_build
    import warp_grid

    return warp_build, warp_grid


def test_partition_preserves_translation(modules):
    _, grid = modules
    v = np.random.default_rng(431).normal(size=(300, 3)) * 15
    for h in (8, 5, 3, 2):
        B = grid.basis(v, h)
        assert B.data.min() >= 0
        assert np.allclose(B.sum(axis=1), 1)
        delta = np.array([0.4, -0.7, 1.2])
        assert np.allclose(B @ np.tile(delta, (B.shape[1], 1)), delta)


def test_prevent_regression(modules):
    build, _ = modules
    gain = np.ones(5)
    old = [dict(iou=0.99, gaps=[]) for _ in gain]
    assert build.supported(gain, old, old)
    for gap in [
        dict(iou=0.987, gaps=[]),
        dict(iou=0.99, gaps=[dict(filled_fraction=0.7)]),
    ]:
        assert not build.supported(gain, old, [*old[:-1], gap])
    for bad in [np.nan, -1]:
        assert not build.supported(np.array([2, 2, 2, 2, bad]), old, old)


def test_reject_without_export(modules, monkeypatch, tmp_path):
    build, _ = modules
    import trimesh

    from viewsculpt import Mesh

    sphere = trimesh.creation.icosphere(subdivisions=2)
    src = tmp_path / "input.glb"
    Mesh(sphere.vertices, sphere.faces).save(src)
    old = src.read_bytes()
    monkeypatch.setattr(build, "lights", lambda *_: None)
    monkeypatch.setattr(build, "loss", lambda *_: np.ones(5))
    monkeypatch.setattr(build, "masks", lambda *_: [dict(iou=1, gaps=[])] * 5)
    attempts = []

    def mock(obj, views, levels, steps, fixed, edge, tv):
        attempts.append(edge)
        return [obj] * len(levels)

    monkeypatch.setattr(build, "refine", mock)
    path = build.process(src, [], tmp_path, tmp_path / "out", 2)
    assert path == src and src.read_bytes() == old and attempts == [140, 600]


def test_variation_gradient(modules):
    _, grid = modules
    import trimesh

    from viewsculpt.mesh import normals

    sphere = trimesh.creation.icosphere(subdivisions=1)
    n = normals(sphere.vertices, sphere.faces)
    reg = grid.variation(sphere.vertices, sphere.faces, 100)
    _, gradient = reg(n)
    direction = np.random.default_rng(8).normal(size=n.shape)
    step = 1e-6
    numerical = (reg(n + step * direction)[0] - reg(n - step * direction)[0]) / (
        2 * step
    )
    assert np.isclose((gradient * direction).sum(), numerical, rtol=1e-6)
    assert np.allclose(gradient.sum(0), 0)


def test_flat_lid_is_not_a_cavity(modules, monkeypatch):
    import warp_carve

    radii = np.arange(1, 40, 0.5)
    zero = np.zeros_like(radii)
    monkeypatch.setattr(
        warp_carve, "profile", lambda *_: ([95.0, 95.0, 40.0], radii, zero, zero)
    )
    with pytest.raises(ValueError, match="no near-vertical"):
        warp_carve.estimate(None, None)

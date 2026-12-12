from pathlib import Path

import numpy as np
import pytest
import trimesh

from viewsculpt.mesh import render, rotation


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import inverse

    return inverse


@pytest.mark.parametrize("angle", ["front", "left", "top", 37])
def test_gradient(api, angle):
    rng = np.random.default_rng(51)
    s = trimesh.creation.icosphere(subdivisions=1, radius=11.4)
    v = np.asarray(s.vertices) + rng.normal(size=s.vertices.shape) * 0.25
    f = np.asarray(s.faces)
    R = rotation(angle)
    ids, bary, z = api.fragments(v @ R.T, f, 32)
    expected, _ = render(v, f, R, 32)
    np.testing.assert_allclose(z, expected, atol=1e-8)
    inside = (ids >= 0) & (bary.min(2) > 0.05)
    assert inside.sum() > 100
    data = [
        (
            R,
            rng.uniform(95, 200, (32, 32)),
            inside,
            np.array([-40.0, 65.0, 75.0, 95.0]),
            np.array([1.0, -2.0, 15.0, 88.0]),
        )
    ]
    loss, g, _ = api.grad(v, f, data)
    assert loss > 0
    for _ in range(3):
        u = rng.normal(size=v.shape)
        h = 1e-6
        delta = (api.grad(v + h * u, f, data)[0] - api.grad(v - h * u, f, data)[0]) / (
            2 * h
        )
        assert delta == pytest.approx((g * u).sum(), rel=2e-5, abs=2e-4)


def test_uniform_sphere(api):
    from viewsculpt import Mesh, prepare

    s = trimesh.creation.icosphere(subdivisions=2, radius=0.7)
    base = Mesh(s.vertices.copy(), s.faces.copy())

    def image(a):
        z, n = base.render(a, 96)
        lum = 90 + np.maximum(0, n @ np.array([-52.0, 60.0, 75.0])) + 12 * n[:, :, 2]
        return np.dstack([lum] * 3 + [255 * np.isfinite(z)]).astype("uint8")

    views = prepare({k: image(k) for k in ["front", "left"]}, 96, aligned=True)
    lit, dark = api.calibrate(base, views, pooled=True)[0][-2:]
    assert np.allclose(lit, [-52, 60, 87, 89.5], atol=3)
    assert np.isfinite(dark).all()
    obj = api.optimize(base, views, steps=3, grazing=True, pooled=True)
    assert np.max(np.linalg.norm(obj.vertices - base.vertices, axis=1)) < 0.02
    assert np.array_equal(obj.faces, base.faces)

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    import part_fit

    return part_fit


def test_projection_matches_front(api):
    p = np.array([101.1, 74.7, 7.0, 5.0, 3.5, -1.0, 1.1])
    y, x = np.indices((192, 192))
    light = [np.array([-50, 58, 78, 90]), np.array([0, 0, 10, 90])]
    r2, gray, dz = api.dome(x, y, p, light)
    t, z, brightness = api.draw(
        x, y, *api.project(*api.shape(p, 20, 192), np.eye(3), 192), light
    )
    ok = t > 0.01
    np.testing.assert_allclose(1 - r2, t, atol=1e-10)
    np.testing.assert_allclose(z[ok], 20 + dz[ok])
    np.testing.assert_allclose(brightness[ok], gray[ok])


def test_bound_after_optimization(api):
    assert not api.plausible(
        np.array([100, 100, 13.1, 4.88, 6.12, -5.12, -3.71, 23]), 192
    )
    assert api.plausible(np.array([100, 100, 8.0, 6.0, 5.0, 1.0, 1.0, 23]), 192)


def test_raised_and_flat(api):
    pytest.importorskip("pymeshlab")
    pytest.importorskip("igl.predicates")
    import trimesh
    from model_audit import names, photo
    from part_build import infer
    from part_holdout import blob

    from viewsculpt import Mesh, prepare

    body = blob([0, 0, 0], [66, 62, 46], 5)
    target = trimesh.util.concatenate([body, blob([26, 29, 36], [6, 7, 5], 4)])
    base = Mesh(body.vertices.copy(), body.faces.copy())
    cap = Mesh(target.vertices.copy(), target.faces.copy())
    for raised in [True, False]:
        views = prepare(
            {
                a: photo(*(cap if raised or a == "front" else base).render(a, 192))
                for a in names
            },
            192,
            aligned=True,
        )
        found = infer(base, views)
        assert len(found) == int(raised)
        if raised:
            center, _ = api.shape(found[0][:7], found[0][7], 192)
            assert np.linalg.norm(center - [26, 29, 36]) < 2

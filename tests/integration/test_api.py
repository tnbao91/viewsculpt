import numpy as np
import pytest
import trimesh
from research_geometry import reconstruct

from viewsculpt import Mesh, prepare
from viewsculpt.evaluation.metrics import score
from viewsculpt.geometry.volume import integrate, lifted
from viewsculpt.inputs.images import ROT


def icon(n=80):
    y, x = np.indices((n, n))
    r = np.hypot(x - n / 2, y - n / 2)
    m = (r < 0.38 * n) & (r > 0.13 * n)
    a = np.zeros((n, n, 4), np.uint8)
    a[m] = [47, 167, 99, 255]
    return a


def test_round_trip(tmp_path):
    r = reconstruct(icon(), model=None, size=80, aligned=True, steps=2, color=True)
    p = r.save(tmp_path / "ring.glb")
    assert p.read_bytes()[:4] == b"glTF"
    loaded = Mesh.load(p)
    mesh = trimesh.Trimesh(loaded.vertices, loaded.faces, process=False)
    assert mesh.is_volume and mesh.euler_number == 0
    assert np.isfinite(loaded.vertices).all() and loaded.colors is not None
    assert np.max(abs(loaded.colors.astype(float) - [47, 167, 99])) <= 1
    z, _ = loaded.render(size=80)
    assert not np.isfinite(z[40, 40])
    assert np.mean(np.isfinite(z) == (icon()[:, :, 3] > 0)) > 0.988
    assert r.report["selected_step"] == np.argmin(
        [x["cost"] for x in r.report["trace"]]
    )
    assert p.with_suffix(".json").exists()


def test_background_and_mask():
    a = icon()
    b = a[:, :, :3].copy()
    b[a[:, :, 3] == 0] = 232
    m = prepare(b, 80, aligned=True)[0].mask
    assert np.array_equal(m, a[:, :, 3] > 0)
    assert np.array_equal(prepare(b, 80, m, True)[0].mask, m)


def test_directions():
    A = np.arange(64**2).reshape(64, 64)
    for name, R in ROT.items():
        assert np.linalg.det(R) == 1
        field = np.broadcast_to(lifted(A, R), (64,) * 3)
        index = (13, 31, 56)
        x, y, _ = R @ (np.array(index) - 31.5)
        assert field[index] == A[int(31.5 - y), int(31.5 + x)], name


def test_six_views(tmp_path):
    n = 64
    d = np.arange(n) - (n - 1) * 0.5
    images = {}
    for key, R in ROT.items():
        w, h, _ = abs(R) @ np.array([20, 23, 12])
        m = (abs(d)[None, :] < w) & (abs(d)[:, None] < h)
        images[key] = np.repeat((m * 255).astype(np.uint8)[:, :, None], 4, 2)
    r = reconstruct(images, aligned=True, size=n, model=None, steps=1)
    assert np.max(abs(np.ptp(r.mesh.vertices, axis=0) * n / 2 - [40, 46, 24])) < 1.5
    assert trimesh.Trimesh(r.mesh.vertices, r.mesh.faces, process=False).is_volume


def test_slopes():
    n = 56
    y, x = np.indices((n, n))
    z = 0.13 * x - 0.19 * y
    z -= z.mean()
    normal = np.broadcast_to(np.array([-0.13, -0.19, 1]), (n, n, 3))
    recovered = integrate(np.ones((n, n), bool), np.zeros_like(z), normal, 0.001)
    assert np.abs(z - recovered).mean() < 0.01


def test_map_api():
    v = prepare(icon(), 80, aligned=True)[0]
    v.normal = np.broadcast_to([0.0, 0.0, 1.0], (80, 80, 3))
    v.depth = np.zeros((80, 80))
    r = reconstruct([v], size=80, model=None, steps=1)
    assert r.report["normal_views"] == ["front"]
    assert np.isfinite(r.mesh.vertices).all()


def test_measures():
    m = reconstruct(icon(), size=64, steps=0, model=None).mesh
    z, p = m.render(37, 96)
    a = score((z, p), (z + 5, p))
    assert a["iou"] == 1 and a["normal_deg"] < 1e-4
    assert a["relative_depth_mae"] < 1e-5 and abs(a["depth_mae"] - 5) < 1e-5
    assert a["detail_corr"] > 0.999


@pytest.mark.parametrize(
    "kw",
    [
        dict(size=8),
        dict(steps=-1),
        dict(tiles=0),
        dict(thickness=0),
        dict(masks=np.zeros((7, 7))),
    ],
)
def test_invalid(kw):
    with pytest.raises(ValueError):
        reconstruct(icon(), model=None, **kw)


def test_empty_and_no_front():
    with pytest.raises(ValueError):
        reconstruct(np.zeros((64, 64, 4), np.uint8), model=None)
    with pytest.raises(ValueError):
        reconstruct({"back": icon()}, model=None)
    with pytest.raises(ValueError):
        reconstruct({"front": icon(), "top": icon()}, model=None)

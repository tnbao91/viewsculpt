"""Independent shadow geometry and conservative fallback."""

import numpy as np
import pytest

from viewsculpt import reconstruct
from viewsculpt.geometry.shadow import fit


def fixture(depth, slope, n=96):
    y, x = np.indices((n, n)) + 0.5

    def rect(x, y):
        return (x >= 20) & (x < 76) & (y >= 25) & (y < 71)

    hole = rect(x, y)
    mask = (x > 8) & (x < n - 8) & (y > 10) & (y < n - 10)

    def channel(direction):
        shadow = hole & ~rect(
            x + direction * depth * slope[0], y + direction * depth * slope[1]
        )
        return np.where(shadow, 52, 193).astype("u1")

    return channel(1), channel(-1), mask, hole


@pytest.mark.parametrize("slope", [(0.4, -0.25), (-0.51, -0.32), (0.27, 0.39)])
@pytest.mark.parametrize("depth", [5, 17, 33, 61])
def test_interval(depth, slope):
    a, b, m, hole = fixture(depth, slope)
    found, stats = fit(a, b, m, np.array(slope))
    assert np.array_equal(found, hole)
    lo, hi = stats["interval"]
    assert lo - 1e-6 <= depth <= hi + 1e-6
    assert stats["iou"] == 1


def test_static_paint_or_saturated_floor():
    s = np.array([0.4, -0.25])
    a, b, m, _ = fixture(24, s)
    with pytest.raises(ValueError):
        fit(a, a, m, s)
    with pytest.raises(ValueError):
        fit(b, a, m, s)
    a, b, m, _ = fixture(250, s)
    with pytest.raises(ValueError):
        fit(a, b, m, s)


def test_cli_and_api(tmp_path):
    pytest.importorskip("igl")
    pytest.importorskip("manifold3d")
    from PIL import Image

    from viewsculpt.cli import main

    n = 96
    a, b, mask, hole = fixture(22, (0.4, -0.25))
    paths = {}
    for k, (w, h) in zip(
        ("front", "left", "back", "right", "top"),
        [(80, 76), (52, 76), (80, 76), (52, 76), (80, 52)],
    ):
        rgb = np.full((n, n, 4), 190, dtype="u1")
        rgb[:, :, 3] = 0
        rgb[(n - h) // 2 : (n + h) // 2, (n - w) // 2 : (n + w) // 2, 3] = 255
        if k == "front":
            rgb[:, :, 0] = a
            rgb[:, :, 2] = b
        paths[k] = tmp_path / f"{k}.png"
        Image.fromarray(rgb).save(paths[k])
    out = tmp_path / "obj.glb"
    main(
        [
            "build",
            str(paths["front"]),
            *[i for k in list(paths)[1:] for i in ("--" + k, str(paths[k]))],
            "--cpu",
            "--aligned",
            "--size",
            "96",
            "--shadow-lights",
            "front",
            "0.4",
            "-0.25",
            "-o",
            str(out),
        ]
    )
    from viewsculpt import Mesh

    z = Mesh.load(out).render("front", n)[0]
    assert abs(z[48, 48] - 4) < 1.5
    for lights in [("front", 0, 0), ("front", np.nan, 0.5), ("missing", 0.1, 0.3)]:
        with pytest.raises(ValueError):
            reconstruct(paths, size=n, aligned=True, model=None, shadow_lights=lights)


def test_round_opening_winding():
    pytest.importorskip("igl")
    pytest.importorskip("manifold3d")
    import trimesh

    from viewsculpt import Mesh, View
    from viewsculpt.geometry.shadow import carve

    m = trimesh.creation.box(extents=[1.5, 1.5, 1])
    obj = Mesh(m.vertices, m.faces)
    y, x = np.indices((96, 96))
    mask = np.isfinite(obj.render("top", 96)[0])
    opening = ((x - 47.5) ** 2 + (y - 47.5) ** 2) < 20**2
    b, rim = carve(obj, View("top", None, mask), opening, 13)
    z = b.render("top", 96)[0]
    assert abs(rim - 36) < 0.01 and abs(z[48, 48] - 23) < 0.01


def test_reentrant_corner():
    s = np.array([-0.46, -0.33])
    y, x = np.indices((128, 128)) + 0.5

    def inside(x, y):
        return (x > 21) & (x < 99) & (y > 24) & (y < 96) & ((x < 62) | (y >= 59))

    region = inside(x, y)

    def exposure(sign):
        dark = region & ~np.logical_and.reduce(
            [
                inside(x + sign * h * s[0], y + sign * h * s[1])
                for h in np.arange(0, 23.01, 0.125)
            ]
        )
        return np.where(dark, 52, 193)

    a, b = exposure(1), exposure(-1)
    opening, info = fit(a, b, np.ones_like(region), s)
    assert np.array_equal(opening, region)
    assert abs(info["depth"] - 23) < 1


def test_flat_export(tmp_path):
    import trimesh

    from viewsculpt import Mesh

    box = trimesh.creation.box()
    colors = np.arange(24, dtype="uint8").reshape(8, 3)
    m = Mesh(box.vertices, box.faces, colors)
    path = tmp_path / "flat.glb"
    m.save(path, flat=True)
    obj = trimesh.load(path, process=False, force="mesh")
    np.testing.assert_allclose(obj.triangles, box.triangles)
    np.testing.assert_allclose(
        obj.vertex_normals[obj.faces],
        np.repeat(box.face_normals[:, None, :], 3, axis=1),
    )
    np.testing.assert_array_equal(
        obj.visual.vertex_colors[obj.faces, :3], colors[box.faces]
    )
    assert len(m.vertices) == 8

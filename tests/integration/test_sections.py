import numpy as np
import pytest
import trimesh
from research_geometry import reconstruct

from viewsculpt import Mesh, View
from viewsculpt.geometry.sections import proposal

pytest.importorskip("igl")
pytest.importorskip("manifold3d")


def views_for(obj):
    mesh = Mesh(
        obj.triangles.reshape(-1, 3) / 48, np.arange(obj.faces.size).reshape(-1, 3)
    )
    out = []
    for k in ["front", "left", "back", "right", "top"]:
        z, n = mesh.render(k, 96)
        rgb = np.uint8(
            (0.3 + 0.6 * np.maximum(n @ [-0.55, 0.55, 0.62], 0))[:, :, None]
            * [165, 205, 184]
        )
        out.append(View(k, rgb, np.isfinite(z)))
    return out


def steps():
    a = trimesh.creation.box([60, 16, 40]).apply_translation([0, -18, 0])
    b = trimesh.creation.box([24, 30, 24]).apply_translation([-12, 4, 0])
    return views_for(trimesh.boolean.union([a, b], engine="manifold"))


def test_step_geometry():
    vs = steps()
    m, r = proposal(vs)
    assert r["mask_errors"] == [0] * 5
    z = m.render("front", 96)[0]
    np.testing.assert_allclose(z[[40, 65], [36, 36]], [12, 20], atol=0.001)
    res = reconstruct(vs, size=96, aligned=True, model=None)
    assert "sections" in res.report


def test_colored_detail():
    vs = steps()
    vs[-1].rgb[48, 48] = 0
    with pytest.raises(ValueError, match="detail"):
        proposal(vs)


def test_disk_geometry():
    vs = views_for(trimesh.creation.cylinder(radius=29, height=26, sections=48))
    m, r = proposal(vs)
    assert r["mask_errors"] == [0] * 5
    assert abs(m.render("front", 96)[0][48, 48] - 13) < 0.01
    vs[1].mask[35, 42] = False
    with pytest.raises(ValueError, match="Opposing"):
        proposal(vs)

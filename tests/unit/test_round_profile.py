import numpy as np
import pytest

from viewsculpt import Mesh, View
from viewsculpt.geometry.round_profile import proposals, refine, solid
from viewsculpt.mesh.surface import conflicts


def scene(angle):
    p = np.array([0, 0, 0, 42, 21, 10, 5, np.deg2rad(angle), 0])
    o = solid(p)
    m = Mesh(o.vertices / 64, o.faces)
    views = []
    for k in ("front", "left", "back", "right", "top"):
        z, n = m.render(k, 128)
        color = (
            (0.42 + 0.55 * np.maximum(0, n @ [0.39, 0.67, 0.61]))[..., None]
            * [151, 180, 213]
        ).astype("uint8")
        views.append(View(k, color, np.isfinite(z)))
    return m, views


@pytest.mark.parametrize("angle", [18, -29])
def test_fit_round_profile(angle):
    m, vs = scene(angle)
    name, _, p, err, _, whole = next(proposals(vs))
    assert whole and name == "front"
    assert abs(np.rad2deg(p[7]) - angle) < 0.6 and err < 0.2
    np.testing.assert_allclose(2 * (p[3:6] + p[6]), [94, 52, 30], atol=1)


def test_preserve_face_detail():
    _, vs = scene(18)
    vs[0].rgb[58:66, 55:61] = 0
    assert next(proposals(vs), None) is None


def test_reject_missing_side():
    _, vs = scene(-29)
    vs[3].mask[58, 68] = False
    assert next(proposals(vs), None) is None


def test_recover_depth():
    pytest.importorskip("igl")
    m, vs = scene(18)
    damaged = Mesh(m.vertices * [1, 1, 0.6], m.faces)
    q, r = refine(damaged, vs)
    assert r and r["whole"]
    assert all(a <= b for a, b in zip(r["mask_errors"], r["before"]))
    assert not len(conflicts(q.vertices, q.faces)[0])
    assert abs(q.render(44, 128)[0][64, 64] - m.render(44, 128)[0][64, 64]) < 1


def test_replace_join():
    pytest.importorskip("igl")
    pytest.importorskip("manifold3d")
    import trimesh

    from viewsculpt.fusion.multiview import topology
    from viewsculpt.geometry.round_profile import replace

    p = np.array([0.0, 30, 0, 40, 12, 5, 4, 0.31, 0])
    post = trimesh.creation.box([8, 64, 8]).apply_translation([0, -6, 0])
    base = trimesh.creation.box([64, 12, 38]).apply_translation([0, -40, 0])
    original = trimesh.creation.box([80, 32, 48]).apply_translation([0, 30, 0])
    obj = trimesh.boolean.union([post, base, original], engine="manifold")
    m = Mesh(obj.vertices / 64, obj.faces)
    vs = [
        View(k, np.zeros((128, 128, 3), np.uint8), np.isfinite(m.render(k, 128)[0]))
        for k in ["front", "left"]
    ]
    q, count = replace(m, 128, p, 50, 0.19, vs)
    assert count == 1 and topology(q.vertices, q.faces) == (1, 0)
    # The old plate must not leave a projecting shelf at the join.
    assert not np.isfinite(q.render("top", 128)[0][42:45, 82:85]).any()
    vs[0].mask[70, 42] = True
    with pytest.raises(ValueError, match="Nonuniform"):
        replace(m, 128, p, 50, 0.19, vs)


def test_unresolved_face_requires_supports():
    _, vs = scene(18)
    vs[0].rgb[58:66, 55:61] = 0
    assert next(proposals(vs, shell=True), None) is None

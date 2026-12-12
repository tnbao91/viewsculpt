import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View, clay


def fragments(radius=0.035):
    main = trimesh.creation.box([1, 1, 1])
    small = trimesh.creation.box([radius] * 3)
    small.apply_translation([0.75, 0, 0])
    tm = trimesh.util.concatenate([main, small])
    return Mesh(tm.vertices, tm.faces)


def test_cleanup_rejects_large_or_separately_visible_part():
    with pytest.raises(ValueError, match="Substantial"):
        clay.dominant(fragments(0.3), [])
    m = fragments()
    mask = np.isfinite(m.render("front", 192)[0])
    with pytest.raises(ValueError, match="separate silhouette"):
        clay.dominant(m, [View("front", None, mask)])
    mask[:, 144:] = False
    obj, info = clay.dominant(m, [View("front", None, mask)])
    assert info["shells"] == 1 and info["removed_pixels"] == {"front": 0}
    assert len(obj.faces) == 12


def test_mirror_preserves_lighting_under_reflection():
    a = np.arange(16).reshape(4, 4)
    rot = np.eye(3)
    light = np.array([10, 11, 12, 13.0])
    r, img, mask, lit, dark = clay.reflected_data([(rot, a, a > 4, light, light / 2)])[
        0
    ]
    assert np.array_equal(img, a[:, ::-1]) and np.array_equal(mask, img > 4)
    assert np.array_equal(lit, [-10, 11, 12, 13]) and np.array_equal(dark, lit / 2)
    assert np.linalg.det(r) == 1


def test_mirror_requires_overhead_agreement():
    views = [View(k, None, np.ones((64, 64), bool)) for k in ["front", "back", "top"]]
    assert clay.bilateral(views)
    views[-1].mask[:5, :5] = False
    assert not clay.bilateral(views)


@pytest.mark.parametrize(
    "error,expected", [(10, False), (9.95, False), (8, True), (np.nan, False)]
)
def test_relight_requires_measurable_improvement(monkeypatch, error, expected):
    m = fragments()
    monkeypatch.setattr(
        clay, "select", lambda *a, **kw: (m.vertices + 0.1, {"selected": 2})
    )
    monkeypatch.setattr(clay, "measure", lambda *a: error)
    q, info = clay.relight(m, [], 10)
    assert info["accepted"] == expected and (q is not m) == expected


def interrupted_leg():
    x, y, z = np.ogrid[:80, :80, :80]
    body = (abs(x - 40) < 18) & (abs(z - 40) < 18) & (abs(y - 51) < 16)
    leg = ((x - 40) ** 2 + (z - 40) ** 2 < 16) & (y >= 20) & (y <= 38)
    return np.where(body | (leg & (y <= 29)), 2.0, -2.0).astype("f"), body | leg


def test_restore_connection_requires_two_missing_projections():
    from viewsculpt.mesh.topology import reconnect

    field, hull = interrupted_leg()
    with pytest.raises(ValueError, match="independent"):
        reconnect(field, field > 0)
    v, f, info = reconnect(field, hull)
    tm = trimesh.Trimesh(v, f, process=False)
    assert tm.body_count == 1 and tm.euler_number == 2 and tm.is_watertight
    assert min(info["recovered_pixels"][::2]) >= 20
    assert info["recovered_pixels"][1] == 0


def test_reject_two_comparable_bodies():
    from viewsculpt.mesh.topology import reconnect

    field, hull = interrupted_leg()
    field[23:57, 3:30, 23:57] = 2
    with pytest.raises(ValueError, match="large"):
        reconnect(field, hull)

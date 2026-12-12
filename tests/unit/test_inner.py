from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, inner
from viewsculpt.inputs.images import ROT, View


def box():
    obj = trimesh.creation.box()
    return Mesh(obj.vertices.copy(), obj.faces.copy())


def views():
    return [
        View(k, None, np.isfinite(box().render(k, 96)[0])) for k in ROT if k != "bottom"
    ]


def test_preserve_face_orientation():
    obj = box()
    d = np.zeros_like(obj.vertices)
    d[0] = [3, 0, 0]
    moved = inner.limit(obj, d)

    def normal(x):
        a, b, c = x[obj.faces.T]
        return np.cross(b - a, c - a)

    n = normal(obj.vertices)
    assert np.all((n * normal(moved)).sum(1) >= 0.25 * (n * n).sum(1))


def test_observed_bottom():
    with pytest.raises(ValueError, match="without a bottom"):
        inner.refine(box(), views() + [SimpleNamespace(name="bottom")])


def test_no_four_supports():
    pytest.importorskip("igl")
    with pytest.raises(ValueError, match="foot contact"):
        inner.refine(box(), views())


@pytest.mark.parametrize(
    "offset,reason", [(0.006, "depth changed"), (0.04, "silhouette changed")]
)
def test_reject_drift(monkeypatch, offset, reason):
    pytest.importorskip("igl.predicates")

    def move(m, vs, tree):
        d = np.zeros_like(m.vertices)
        d[:, 2] = offset
        return d, True

    monkeypatch.setattr(inner, "displacement", move)
    with pytest.raises(ValueError, match=reason):
        inner.refine(box(), views())


def test_repair_rechecked(monkeypatch):
    pytest.importorskip("igl.predicates")
    m = box()

    def move(m, vs, tree):
        return np.zeros_like(m.vertices), False

    def broken(start, proposed, faces):
        v = start.copy()
        v[0] += [3, 0, 0]
        return v, dict(fallback=False)

    monkeypatch.setattr(inner, "displacement", move)
    monkeypatch.setattr(inner, "guard", broken)
    with pytest.raises(ValueError, match="orientation after repair"):
        inner.refine(m, views())


def test_local_widening_is_protected_even_with_skipped_row():
    mask = np.zeros((50, 64), bool)
    mask[:, 6:18] = mask[:, 46:58] = True
    mask[12, :] = True
    mask[25:29, 18:22] = True
    y = np.arange(len(mask))
    w = inner.protect_widths(dict(front=mask, left=mask), 5, 44, 6, y)
    assert np.all(w[25:29] == 0) and w[36] == 1
    assert np.all(w[:18] == 1)


def test_simple_taper_has_no_pad():
    mask = np.zeros((40, 64), bool)
    for i in range(len(mask)):
        mask[i, 5 : 20 - i // 5] = mask[i, 42 + i // 5 : 58] = True
    assert np.all(
        inner.protect_widths(dict(front=mask, left=mask), 0, 39, 6, np.arange(40)) == 1
    )


def test_local_recovery_only_freezes_nearby_rays():
    m = box()
    proposed = Mesh(m.vertices + 0.01, m.faces)
    mask = np.zeros((96, 96), bool)
    mask[24, 24] = True
    delta = inner.freeze_conflicts(m, proposed, [(views()[0], mask)], 96, 0)
    lock = (m.vertices[:, 0] < 0) & (m.vertices[:, 1] > 0)
    assert (delta[lock] == 0).all()
    np.testing.assert_allclose(delta[~lock], 0.01)


def test_sparse_conflict_retries_before_acceptance(monkeypatch):
    pytest.importorskip("igl.predicates")
    m = box()
    vs = views()
    delta = np.zeros_like(m.vertices)
    delta[0, 0] = 0.01
    monkeypatch.setattr(inner, "displacement", lambda *args: (delta, False))

    def render(mesh, name, n):
        z = np.zeros((n, n))
        if mesh.vertices[0, 0] > -0.5:
            z[72, 24] = 1
        return z, None

    monkeypatch.setattr(Mesh, "render", render)
    result, report = inner.refine(m, vs)
    assert report["local_retries"] == 1 and report["depth_max"] == 0
    np.testing.assert_array_equal(result.vertices, m.vertices)


def test_small_gap_requires_contiguous_rows():
    mask = np.zeros((40, 70), bool)
    mask[:, 4:22] = mask[:, 48:66] = True
    mask[10:13, 22] = mask[10:13, 47] = True

    def protection():
        return inner.protect_widths(
            dict(front=mask, left=mask), 0, 39, 5, np.arange(40)
        )

    assert 0 < protection()[11] < 1
    mask[11, :] = True
    assert np.all(protection() == 1)


def test_translation_does_not_shrink_gap():
    mask = np.zeros((32, 64), bool)
    mask[:, 8:19] = mask[:, 41:52] = True
    mask[10:17] = np.roll(mask[10:17], 2, axis=1)
    assert np.all(
        inner.protect_widths(dict(front=mask, left=mask), 0, 31, 6, np.arange(32)) == 1
    )


def test_offset_filter_locks_stationary_vertices():
    obj = box()
    d = np.zeros_like(obj.vertices)
    d[0] = [0.02, 0.01, 0.01]
    result = inner.regularize(obj, d)
    np.testing.assert_array_equal(result[1:], d[1:])
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(inner.regularize(obj, d * 0), d * 0)


def test_coherent_dip_in_one_view():
    plain = np.zeros((40, 70), bool)
    plain[:, 4:22] = plain[:, 48:66] = True
    dip = plain.copy()
    dip[11:14, 22] = dip[11:14, 47] = True
    assert (
        inner.protect_widths(dict(front=dip, left=plain), 0, 39, 5, np.arange(40))[12]
        == 0
    )


def test_contours_need_four_separate_closed_loops():
    blocks = [
        trimesh.creation.box(extents=[7, 16, 7]).apply_translation([x, 0, z])
        for x in (-10, 10)
        for z in (-10, 10)
    ]

    def check(items):
        m = trimesh.util.concatenate(items)
        return inner.four_sections(m.vertices, m.faces, [-6, 0, 6], np.zeros(2))

    assert check(blocks)
    assert not check(blocks[:3])
    assert not check(blocks + [trimesh.creation.box(extents=[22, 1, 5])])
    assert not check(blocks[:3] + [blocks[0].copy().apply_translation([-10, 0, 0])])


def test_independent_gate_rejects_joined_feet():
    from types import SimpleNamespace

    mask = np.zeros((96, 96), bool)
    mask[10:87, 15:80] = True
    views = [SimpleNamespace(name=k, mask=mask) for k in ROT if k != "bottom"]
    with pytest.raises(ValueError, match="foot contact"):
        inner.without_belly(box(), views)


def test_compensation_reverts_on_unstable_faces(monkeypatch):
    obj = box()
    d = np.full_like(obj.vertices, 0.007)
    attempts = []

    def reject(m, candidate):
        attempts.append(candidate.copy())
        candidate[:] = np.nan
        raise ValueError("Unstable triangle orientation")

    monkeypatch.setattr(inner, "limit", reject)
    result = inner.regularize(obj, d)
    assert len(attempts) == 1
    assert np.isfinite(result).all()
    assert not np.allclose(result, attempts[0])

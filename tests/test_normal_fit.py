import json

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View, clay, envelope, normal_fit


def fixture():
    t = trimesh.creation.icosphere(radius=0.71, subdivisions=2)
    obj = Mesh(t.vertices.copy(), t.faces.copy())
    views = []
    for k in ("front", "left", "back", "right", "top", "bottom"):
        z, g = obj.render(k, 64)
        gray = 80 + 120 * np.maximum(g @ [0.3, 0.5, 0.6], 0)
        views.append(View(k, np.repeat(gray[:, :, None], 3, 2), np.isfinite(z)))
    return obj, views


def test_side_and_bottom_must_agree():
    _, vs = fixture()
    assert normal_fit.symmetric(vs) and normal_fit.symmetric(vs[:-1])
    assert not normal_fit.symmetric(vs[:-2])
    vs[-1].mask[:, :20] = False
    assert not normal_fit.symmetric(vs)
    vs[1].mask[:, :20] = False
    assert not normal_fit.symmetric(vs[:-1])


def test_flat_light():
    m, vs = fixture()
    vs[1].rgb[:] = 80
    with pytest.raises(ValueError, match="shading"):
        normal_fit.propose(m, vs, mirror=False)


@pytest.mark.parametrize(
    "after,mask,hole,scale,ok",
    [
        (98, 0, 0, 1, True),
        (99, 0, 0, 1, False),
        (90, 0.002, 0, 1, False),
        (90, 0, 0.021, 1, False),
        (90, 0, 0, 1.005, False),
    ],
)
def test_guard(monkeypatch, after, mask, hole, scale, ok):
    m, vs = fixture()
    other = Mesh(m.vertices * scale, m.faces)
    monkeypatch.setattr(normal_fit, "propose", lambda *a, **kw: (other, {}))
    monkeypatch.setattr(clay, "measure", lambda o, _: 100 if o is m else after)
    monkeypatch.setattr(envelope, "compare", lambda *args: ([mask], [hole]))
    out, stats = normal_fit.refine(m, vs)
    assert out is (other if ok else m)
    assert stats["selected"] is ok
    json.dumps(stats, allow_nan=False)


def test_scalar_offsets():
    pytest.importorskip("igl.predicates")
    from viewsculpt.mesh import normals

    obj, views = fixture()
    candidate, info = normal_fit.propose(obj, views[:5], mirror=True)
    delta = candidate.vertices - obj.vertices
    tangent = np.cross(normals(obj.vertices, obj.faces), delta)
    assert np.max(np.linalg.norm(tangent, axis=1)) < 1e-6
    assert info["iterations"] > 0 and info["mirror"]
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize(
    "score,drift,holes,ok",
    [
        (90, [-0.001, 0], [], True),
        (100, [-0.001, 0], [], False),
        (90, [-0.001, 0.0001], [], False),
        (90, [0, 0], [], False),
        (90, [-0.001, 0], [0.001], False),
    ],
)
def test_contour_acceptance(monkeypatch, score, drift, holes, ok):
    pytest.importorskip("igl.predicates")
    obj, views = fixture()
    monkeypatch.setattr(clay, "measure", lambda m, _: 100 if m is obj else score)
    monkeypatch.setattr(envelope, "compare", lambda *args: (drift, holes))
    out, stats = normal_fit.settle_outline(obj, views[:5])
    assert stats["selected"] is ok and (out is obj) != ok
    json.dumps(stats, allow_nan=False)


def test_pin_gap_only_near_aperture():
    pytest.importorskip("igl.predicates")
    obj, views = fixture()
    views[0].mask[28:36, 28:36] = False
    other = Mesh(obj.vertices * 0.995, obj.faces)
    pinned, report = normal_fit.pin_gaps(obj, other, views)
    assert 0 < report["pinned"] < len(obj.vertices)
    close = np.linalg.norm(obj.vertices[:, :2], axis=1) < 0.08
    far = np.linalg.norm(obj.vertices[:, :2], axis=1) > 0.45
    assert close.any() and far.any()
    np.testing.assert_allclose(pinned.vertices[close], obj.vertices[close], atol=1e-7)
    np.testing.assert_allclose(pinned.vertices[far], other.vertices[far], atol=1e-7)
    assert normal_fit.pin_gaps(obj, other, views[1:]) is None


@pytest.mark.parametrize("final_drift,ok", [(0, True), (0.1, False)])
def test_gap_retry_checked_again(monkeypatch, final_drift, ok):
    obj, vs = fixture()
    first = Mesh(obj.vertices * 0.999, obj.faces)
    second = Mesh(obj.vertices * 0.998, obj.faces)
    monkeypatch.setattr(normal_fit, "propose", lambda *a, **kw: (first, {}))
    monkeypatch.setattr(normal_fit, "pin_gaps", lambda *a: (second, {}))
    monkeypatch.setattr(clay, "measure", lambda m, _: 100 if m is obj else 90)
    monkeypatch.setattr(
        envelope, "compare", lambda a, b, c: ([0], [0.4 if b is first else final_drift])
    )
    out, info = normal_fit.refine(obj, vs)
    assert out is (second if ok else obj)
    assert info["gap_retry"]["initial_holes"] == [0.4]
    assert info["hole_drift"] == [final_drift]

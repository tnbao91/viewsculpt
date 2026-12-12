import json

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View, clay, detail, envelope


def mesh_views(t):
    obj = Mesh(t.vertices.copy(), t.faces.copy())
    views = []
    for k in ["front", "left", "back", "right", "top"]:
        z, g = obj.render(k, 64)
        gray = 90 + 100 * np.maximum(g @ [0.3, 0.7, 0.6], 0)
        views.append(View(k, np.repeat(gray[:, :, None], 3, 2), np.isfinite(z)))
    return obj, views


def test_hole_preserved():
    m, vs = mesh_views(
        trimesh.creation.torus(
            major_radius=0.49, minor_radius=0.16, major_sections=64, minor_sections=16
        )
    )
    o = envelope.envelope(m, vs)
    t = trimesh.Trimesh(o.vertices, o.faces, process=False)
    assert t.is_volume and t.euler_number == 0 and t.body_count == 1
    filled = mesh_views(trimesh.creation.icosphere(radius=0.68))[0]
    assert max(envelope.compare(m, filled, vs)[1]) > 0.95


def test_clean_sphere_gate():
    m, vs = mesh_views(trimesh.creation.icosphere(radius=0.68))
    out, info = envelope.rebuild(m, vs)
    assert out is m and not info["trials"]
    json.dumps(info, allow_nan=False)


def test_reject_disconnection():
    a = trimesh.creation.icosphere(radius=0.25)
    m, vs = mesh_views(
        trimesh.util.concatenate(
            [a.copy().apply_translation([x, 0, 0]) for x in [-0.44, 0.44]]
        )
    )
    with pytest.raises(ValueError, match="Disconnected"):
        envelope.envelope(m, vs)


@pytest.mark.parametrize(
    "ratio,drift,hole,accepted",
    [
        (1.0, 0.0, 0.0, True),
        (1.05, 0.0, 0.0, False),
        (1.0, 0.002, 0.0, False),
        (1.0, 0.0, 0.03, False),
    ],
)
def test_acceptance(monkeypatch, ratio, drift, hole, accepted):
    pytest.importorskip("igl.predicates")
    obj, vs = mesh_views(trimesh.creation.icosphere(radius=0.68, subdivisions=1))
    other = Mesh(obj.vertices * ratio ** (1 / 3), obj.faces)
    monkeypatch.setattr(
        envelope, "evidence", lambda *_: dict(residual=0.02, jumps=0.03)
    )
    monkeypatch.setattr(envelope, "envelope", lambda *_: other)
    monkeypatch.setattr(envelope, "compare", lambda *_: ([drift], [hole]))
    monkeypatch.setattr(
        clay, "select", lambda *a, **k: (other.vertices, dict(selected=2))
    )
    monkeypatch.setattr(clay, "measure", lambda m, v: 20 if m is obj else 10)
    monkeypatch.setattr(clay, "relight", lambda m, *a: (m, dict(accepted=False)))
    monkeypatch.setattr(detail, "refine_detail", lambda m, *a: (m, dict(selected=None)))
    result, report = envelope.rebuild(obj, vs)
    assert (result is not obj) == accepted
    assert report["selected"] == int(accepted)
    assert not report["trials"][-1]["accepted"]
    json.dumps(report, allow_nan=False)

import json

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View, clay, detail, envelope, grooves


def pattern():
    v = np.full((96, 96), 180.0)
    v[35, 20:76] = 110
    v[45, 20:76] = 194
    v[36:45, 20] = 115
    v[36:45, 75] = 193
    return v


def test_require_endcaps():
    a = pattern()
    assert list(grooves.scans(a, a > 0, 180)) == [(20, 75, 35, 45)]
    a[36:45, 75] = 180
    assert not list(grooves.scans(a, a > 0, 180))


@pytest.mark.parametrize("vertical", [True, False])
def test_confirm_relief(monkeypatch, vertical):
    monkeypatch.setattr(
        grooves, "pooled_light", lambda samples: ([-0.5, 0.5, 100, 80], [0, 0, 0, 80])
    )
    a = pattern()
    z = np.full_like(a, 12.0)
    if vertical:
        a = a.T
    view = View("front", np.repeat(a[:, :, None], 3, 2), a > 0)
    m = Mesh(None, None)
    monkeypatch.setattr(m, "render", lambda *_: (z, view.rgb))
    assert not list(grooves.detect(m, [view]))
    (z.T if vertical else z)[36:45, 20:76] -= 3
    assert list(grooves.detect(m, [view]))[0][1] == (
        (35, 45, 20, 75) if vertical else (20, 75, 35, 45)
    )
    view.rgb[:, :, 0] -= 60
    assert not list(grooves.detect(m, [view]))


def test_boundary():
    f = np.array([[0, 1, 2], [0, 2, 3]])
    assert set(grooves.boundary(f)) == set(range(4))
    with pytest.raises(ValueError):
        grooves.boundary(np.vstack([f, f + 4]))


@pytest.mark.parametrize(
    "loss,drift,selected", [(8, 0, True), (10, 0, False), (8, 0.01, False)]
)
def test_validate_fit(monkeypatch, loss, drift, selected):
    pytest.importorskip("igl.predicates")
    t = trimesh.creation.box()
    m = Mesh(t.vertices.copy(), t.faces.copy())
    obj = Mesh(m.vertices * 0.998, m.faces)
    monkeypatch.setattr(
        grooves, "detect", lambda *_: [("front", (20, 75, 35, 45), 12, 9)]
    )
    monkeypatch.setattr(grooves, "patch", lambda *_: obj)
    monkeypatch.setattr(clay, "measure", lambda o, v: 10 if o is m else loss)
    monkeypatch.setattr(detail, "refine_detail", lambda o, *_: (o, dict(selected=None)))
    monkeypatch.setattr(clay, "relight", lambda o, *_: (o, dict(accepted=False)))
    monkeypatch.setattr(envelope, "compare", lambda *_: ([drift], []))
    out, report = grooves.restore(m, [View("front", None, pattern() > 0)])
    assert report["selected"] == selected and (out is obj) == selected
    json.dumps(report, allow_nan=False)

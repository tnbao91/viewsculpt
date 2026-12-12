import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, arches, clay, envelope


def masks():
    m = np.zeros((96, 96), bool)
    m[10:68, 12:84] = True
    m[68:84, 16:30] = m[68:84, 66:80] = True
    return [
        SimpleNamespace(name=k, mask=m.copy())
        for k in ["front", "left", "back", "right"]
    ]


def test_two_bands_are_insufficient():
    vs = masks()
    assert arches.detect(vs) == (83, 68, 7.0)
    obj = object()
    out, reason = arches.refine(obj, vs)
    assert out is obj and "central" in reason["reason"]
    for v in vs:
        v.mask[68:71, 42:54] = True
    with pytest.raises(ValueError, match="taper"):
        arches.prepare(obj, vs)


def test_common_base():
    vs = masks()
    for v in vs:
        v.mask[82:89, 12:84] = True
    with pytest.raises(ValueError, match="contact"):
        arches.detect(vs)


def test_inconsistent_views():
    vs = masks()
    vs[-1].mask[:10] = True
    with pytest.raises(ValueError, match="disagree"):
        arches.detect(vs)


@pytest.mark.parametrize(
    "score,drift,hole,ratio,ok",
    [
        (98, 0, 0, 1, True),
        (99, 0, 0, 1, False),
        (90, 0.002, 0, 1, False),
        (90, 0, 0.03, 1, False),
        (90, 0, 0, 0.95, False),
    ],
)
def test_decision(monkeypatch, score, drift, hole, ratio, ok):
    pytest.importorskip("igl.predicates")
    sphere = trimesh.creation.icosphere(radius=0.6, subdivisions=1)
    obj = Mesh(sphere.vertices.copy(), sphere.faces.copy())
    raw = Mesh(obj.vertices * ratio ** (1 / 3), obj.faces)
    monkeypatch.setattr(arches, "prepare", lambda *_: (None, lambda v: v, 0, 0, {}))
    monkeypatch.setattr(arches, "warp", lambda *_: (raw, 0))
    monkeypatch.setattr(clay, "measure", lambda m, _: 100 if m is obj else score)
    monkeypatch.setattr(clay, "relight", lambda *_: (raw, dict(accepted=True)))
    monkeypatch.setattr(envelope, "compare", lambda *_: ([drift], [hole]))
    out, report = arches.refine(obj, masks())
    assert report["selected"] is ok and (out is obj) != ok
    json.dumps(report, allow_nan=False)

"""Geometry and image gates for a planar swept tube."""

import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, grip
from viewsculpt.images import prepare


def test_field_rotation():
    p = np.array([[10, 8, 0], [14, 0, 2], [17, 0, 0], [14, 0, 0]], float)
    q = np.array([0, 0, 10, 0, 2, 4, 2], float)
    np.testing.assert_allclose(grip.field(p, q), [0, 0, 1, -2])
    q[0] = np.pi / 2
    np.testing.assert_allclose(
        grip.field(p[:, [2, 1, 0]] * [-1, 1, 1], q), [0, 0, 1, -2], atol=1e-8
    )


def test_local_projection_pins_body():
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    t = v.copy()
    t[2, 1] = -1
    out = grip.preserve(v, t, np.array([[0, 1, 2]]), np.array([False, False, True]))
    np.testing.assert_array_equal(out[:2], v[:2])
    assert out[2, 1] > 0.15


@pytest.mark.skipif(os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Uses saved GLB")
def test_handle_and_conflicting_view(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "bench"))
    from grip_case import model, pics

    m = Mesh.load(root / "audit/handle/release/turn.glb")
    vs = prepare(pics(model("turn")), 192, aligned=True)
    obj, info = grip.refine(m, vs)
    assert info["photo_after"] < info["photo_before"]
    np.testing.assert_array_equal(m.faces, obj.faces)
    for v in vs:
        if v.name == "top":
            v.mask[:] = False
    with pytest.raises(ValueError):
        grip.refine(m, vs)

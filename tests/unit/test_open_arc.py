from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from viewsculpt.fusion.sweep import sweep
from viewsculpt.geometry.open_arc import cut, validate
from viewsculpt.inputs.images import ROT


def supports(gains, **kwargs):
    fields = dict(
        gain=gains, signed=[800, 500], fraction=0.67, after=6800, before=10000
    )
    fields.update(kwargs)
    return validate(
        fields,
        [SimpleNamespace(R=ROT[k]) for k in ("front", "back", "left", "right", "top")],
    )


def test_opening_requires_multiple_axes():
    assert not supports([600, 700, 0, 0, 0])
    assert supports([600, 0, 700, 0, 0])
    assert not supports([600, 0, 700, 0, -400])
    assert not supports([600, 0, 700, 0, 0], signed=[0, 1300])
    assert not supports([600, 0, 700, 0, 0], fraction=0.49)
    assert not supports([600, 0, 700, 0, 0], after=9900)


@pytest.mark.parametrize("at", [-0.25, 0, 43.22, 255.75, 256.6])
def test_ends_and_periodic_seam(at):
    base = sweep(
        192,
        np.array([[0, 0, 0], [0, 55, 0], [55, 0, 0]]),
        np.array([0.0, 0.0, 1.0]),
        8,
        1,
    )
    before = base.vertices.copy()
    opened = cut(base, at, 2.5)
    twin = cut(base, at + 256, 2.5)
    assert np.array_equal(before, base.vertices)
    assert np.allclose(opened.vertices, twin.vertices)
    tm = trimesh.Trimesh(opened.vertices, opened.faces, process=False)
    assert tm.euler_number == 2 and tm.body_count == 1 and tm.is_volume
    assert np.min(tm.area_faces) > 1e-10

from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from skimage.measure import marching_cubes

from viewsculpt.fusion.branches import proposal, shrink


def masks(rows_front, rows_side):
    def mask(rows):
        a = np.zeros((96, 96), bool)
        a[8:82, 16:80] = True
        a[8 : 8 + rows, 34:58] = False
        return a

    return [
        SimpleNamespace(name=name, mask=mask(n))
        for name, n in [
            ("front", rows_front),
            ("back", rows_front),
            ("left", rows_side),
            ("right", rows_side),
        ]
    ]


def test_axis_tracks_projection():
    assert proposal(masks(45, 25))["axis"] == 0
    assert proposal(masks(25, 45))["axis"] == 2
    assert proposal(masks(8, 40)) is None
    assert proposal(masks(0, 0)) is None


def test_open_removes_thin_bridge():
    x, y, z = np.indices((64, 64, 64), dtype="f") - 31.5
    pillars = (abs(abs(x) - 14) < 9) & (abs(y) < 23) & (abs(z) < 9)
    base = (abs(x) < 23) & (abs(y + 16) < 9) & (abs(z) < 10)
    bridge = (abs(x) < 14) & (abs(y - 11) < 1.1) & (abs(z) < 1.1)
    a = np.where(pillars | base | bridge, 1.0, -1.0).astype("f")
    v, f, *_ = marching_cubes(a, 0)
    assert trimesh.Trimesh(v, f, process=False).euler_number == 0
    info = {"radius": 4}
    v, f = shrink(a, info)
    t = trimesh.Trimesh(v, f, process=False)
    assert t.is_watertight and t.body_count == 1 and t.euler_number == 2
    assert info["selected"] == 4


def test_reject_disconnected_and_too_thin():
    x, y, z = np.indices((48, 48, 48), dtype="f") - 23.5
    for r in [8, 1]:
        a = r - np.sqrt((abs(x) - 12) ** 2 + y * y + z * z)
        with pytest.raises(ValueError, match="Opening"):
            shrink(a, {"radius": 6})


def test_keep_ring():
    x, y, z = np.indices((64, 64, 64), dtype="f") - 31.5
    a = 9 - np.hypot(np.hypot(x, z) - 18, y)
    v, f = shrink(a, {"radius": 5})
    t = trimesh.Trimesh(v, f, process=False)
    assert t.is_watertight and t.body_count == 1 and t.euler_number == 0

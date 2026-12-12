import numpy as np
import trimesh
from skimage.measure import marching_cubes

from viewsculpt.mesh.topology import recover


def slab(hole=False, offset=0):
    x, y, z = np.indices((49, 49, 49), dtype="f") - 24
    radius = np.hypot(x, y)
    hull = (radius < 19) & (abs(z) < 15)
    if hole:
        hull &= radius > 4
    field = np.minimum(18.3 - radius, 3.3 - abs(z))
    field = np.clip(np.minimum(field, radius - 3.5), -3, 3)
    v, f, *_ = marching_cubes(field, 0, allow_degenerate=False)
    c = np.ones((49, 49, 1), dtype="f")
    pairs = {2: {1: (c + offset, z[:1, :1]), -1: (c - offset, -z[:1, :1])}}
    return field, hull, pairs, v, f


def test_restore_missing_interior():
    args = slab()
    v, f, info = recover(*args)
    t = trimesh.Trimesh(v, f, process=False)
    assert info["accepted"] and info["before"] == 0
    assert t.is_watertight and t.euler_number == 2 and t.body_count == 1


def test_visible_opening_preserved():
    args = slab(hole=True)
    v, f, info = recover(*args)
    assert not info["accepted"] and info["missing"] == 0
    assert v is args[3] and f is args[4]


def test_disconnected_addition_rejected():
    args = slab(offset=13)
    v, f, info = recover(*args)
    assert info["missing"] > 0 and not info["accepted"]
    assert v is args[3] and f is args[4]


def test_only_one_depth_observation():
    args = slab()
    del args[2][2][-1]
    assert not recover(*args)[2]["accepted"]

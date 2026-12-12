import numpy as np
import pytest

from viewsculpt.geometry.round_profile import extract
from viewsculpt.inputs.images import View
from viewsculpt.refinement.stereo_relief import Raised, plane_depth, raised, rim_depth


@pytest.mark.parametrize("depth", [-6.25, 5, 11.5])
def test_plane_displacement_and_consensus(depth):
    y, x = np.indices((128, 128))
    side = 55 + 0.4 * x + 0.3 * y
    front = 55 + 0.4 * (32 + 0.5 * x - depth / 0.9) + 0.3 * y
    args = ((22, 106, 34, 94), 32, 0.9, 0.5, 16)
    assert plane_depth(front, side, *args) == pytest.approx(depth, abs=0.13)
    front[64:] += 4
    assert plane_depth(front, side, *args) is None
    assert plane_depth(front * 0, side, *args) is None


def test_parallel_rim_parallax():
    a = np.zeros((128, 128))
    b = a.copy()
    a[42:46, 24:104] = 90
    b[42:46, 44:76] = 90
    assert rim_depth(a, b, (24, 104, 42, 86), 32, 0.9, 0.5) == pytest.approx(9, abs=0.5)
    b[42:46, :] = 0
    assert rim_depth(a, b, (24, 104, 42, 86), 32, 0.9, 0.5) is None


def test_signed_extraction():
    p = np.array([0.0, 0.0, 0.0, 30.0, 16.0, 5.0, 3.0, 0.4, 0.0])
    tool = Raised(np.array([0, 0, 10]), np.array([16, 9, 4]))
    from viewsculpt.geometry.round_profile import matrix

    obj = extract(p, tool=tool)
    assert obj.is_volume
    local = obj.vertices @ matrix(*p[7:])
    assert local[:, 2].max() == pytest.approx(14, abs=0.02)
    assert (local[abs(local[:, 0]) > 20, 2]).max() == pytest.approx(8, abs=0.02)


@pytest.mark.parametrize("level", [128, 121, 175])
def test_raised_requires_both_walls(level):
    p = np.array([0.0, 0.0, 0.0, 53.0, 29.0, 9.0, 3.0, 0.42, 0])
    vs = [
        View(name, np.zeros((128, 128, 3), np.uint8), np.ones((128, 128), bool))
        for name in ["front", "left", "back", "right", "top"]
    ]
    a = vs[0].rgb
    a[:] = 120
    a[46:80, 29:88] = level
    a[46:80, 88:93] = 45
    a[46:48, 29:93] = 170
    a[78:80, 29:93] = 170
    assert raised(p, vs) is None
    b = vs[1].rgb
    b[46:80, 64:69] = np.array([45, 80, 95, 75, 35])[None, :, None]
    q = raised(p, vs)
    assert isinstance(q, Raised)
    assert 5 < 2 * q.half[2] - 2 < 9
    b[:, 64:69] = np.array([45, 80, 95, 75, 35])[None, :, None]
    assert raised(p, vs) is None


def test_shaded_wall_exit_requires_consistent_disparity():
    from viewsculpt.refinement.stereo_relief import wall_exit

    side = np.full((24, 40), 118.0)
    side[:, 9:19] = [92, 76, 65, 65, 65, 65, 65, 65, 70, 108]
    rows = slice(2, 22)
    assert wall_exit(side, rows, 9, 29, 118) == pytest.approx(17.5)
    side[12:, 15:19] = 118
    assert wall_exit(side, rows, 9, 29, 118) is None
    assert wall_exit(side * 0, rows, 9, 29, 118) is None

import json

import numpy as np
import pytest
from research_geometry import reconstruct

from viewsculpt import Mesh
from viewsculpt.mesh.surface import conflicts, guard

pytest.importorskip("igl.predicates")


def test_local_repair_keeps_unrelated_vertices():
    points = np.array(
        [
            [-1.0, -1, 0],
            [1, -1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [3, 0, 0],
            [3, 1, 0],
            [4, 0, 0],
        ]
    )
    refined = points.copy()
    refined[3, 2] = -0.4
    refined[6:, 2] = 0.5
    faces = np.arange(9).reshape(-1, 3)
    checked, log = guard(points, refined, faces)
    assert log["checks"][0]["pairs"] == 1 and log["checks"][-1]["pairs"] == 0
    assert log["changed"] == 6
    np.testing.assert_array_equal(checked[6:], refined[6:])


def test_precision_collapse():
    v = np.array([[1.0, 0, 0], [1.0, 1, 0], [1.0 + 1e-9, 0, 0]])
    f = np.array([[0, 1, 2]])
    with pytest.raises(ValueError, match="No intersection-free"):
        guard(v, v, f)
    initial = v.copy()
    initial[2, 0] = 1.2
    out, log = guard(initial, v, f)
    assert log["checks"][0]["tiny"] == 1
    assert conflicts(out, f)[0].size == 0


def test_export_round_trip(tmp_path):
    y, x = np.indices((67, 67))
    rgb = np.zeros((67, 67, 4), np.uint8)
    rgb[np.hypot(y - 33, x - 33) < 23] = [180, 190, 200, 255]
    result = reconstruct(
        rgb, model=None, size=67, aligned=True, color=True, check_surface=True
    )
    path = result.save(tmp_path / "guard.glb")
    m = Mesh.load(path)
    assert m.colors is not None
    assert conflicts(m.vertices, m.faces)[0].size == 0
    assert json.loads(path.with_suffix(".json").read_text())["surface"]["checks"][
        -1
    ] == dict(tiny=0, pairs=0)

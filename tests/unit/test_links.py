import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, View
from viewsculpt.fusion.multiview import topology
from viewsculpt.geometry.crossbar import detect
from viewsculpt.geometry.filament import finish
from viewsculpt.mesh.surface import conflicts

pytest.importorskip("igl")
pytest.importorskip("manifold3d")


def scene(thread, shift=0, width=16):
    top = trimesh.creation.box([66, 10, 18]).apply_translation([0, 27, 0])
    low = trimesh.creation.box([4, 10, 4]).apply_translation([8, 9, 0])
    weights = trimesh.creation.box([width, 16, 14]).apply_translation([8, -3, 0])
    low = trimesh.boolean.union([weights, low], engine="manifold")
    raw = trimesh.util.concatenate([top, low])
    m = Mesh((raw.vertices / 48).astype("f").astype(float), raw.faces)
    if thread:
        pin = trimesh.creation.cylinder(
            segment=[[8 + shift, 12, 0], [8 + shift, 24, 0]], radius=1.1, sections=16
        )
        raw = trimesh.util.concatenate([raw, pin])
    ref = Mesh(raw.vertices / 48, raw.faces)
    vs = [
        View(k, np.zeros((96, 96, 3), np.uint8), np.isfinite(ref.render(k, 96)[0]))
        for k in ("front", "left", "back", "right", "top")
    ]
    return m, vs


@pytest.mark.parametrize("width", [15, 16])
def test_thread(width):
    m, vs = scene(True, width=width)
    result, report = finish(m, vs)
    assert report["selected"] and report["method"] == "strand"
    assert topology(result.vertices, result.faces) == (1, 0)
    assert not len(conflicts(result.vertices, result.faces)[0])
    assert sum(report["mask_errors"]) < sum(report["before"])


def test_unrelated_strand():
    for m, vs in [scene(False), scene(True, 14)]:
        result, report = finish(m, vs)
        assert not report["selected"] and result is m


def test_one_sided_gap():
    m, vs = scene(True)
    blank = scene(False)[1]
    vs[2] = blank[2]
    vs[3] = blank[3]
    assert not finish(m, vs)[1]["selected"]


def test_open_stand():
    _, vs = scene(False)
    with pytest.raises(ValueError):
        detect(vs[0], vs[1], vs[4])

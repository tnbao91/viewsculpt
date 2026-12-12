import numpy as np
import pytest
from research_geometry import reconstruct

from viewsculpt import Mesh, View
from viewsculpt.geometry.contour import errors
from viewsculpt.geometry.matching import footprints

pytest.importorskip("igl")
pytest.importorskip("manifold3d")


def scene(color=True, unequal=False):
    parts = [(20, 32, 18, 32, 9), (60, 74, 53, 65, 26 if unequal else 9)]
    vs = []
    for name in ["front", "back", "left", "right", "top"]:
        label = np.zeros((96, 96), int)
        if name == "top":
            label[12:78, 9:87] = 1
        elif name in ("front", "back"):
            label[68:80, 9:87] = 1
        else:
            label[68:80, 12:78] = 1
        for x, X, z, Z, r in parts:
            if name == "top":
                label[z:Z, x:X] = 2
            elif name in ("front", "back"):
                label[r:68, x:X] = 2
            else:
                label[r:68, z:Z] = 2
        if name in ("back", "right"):
            label = label[:, ::-1]
        rgb = np.uint8(
            [[0, 0, 0], [120, 165, 98], [205, 61, 38] if color else [120, 165, 98]]
        )[label]
        vs.append(View(name, rgb, label > 0))
    return vs


def test_multiple_assignments():
    vs = scene(False)
    r = reconstruct(vs, size=96, aligned=True, model=None)
    choices = list(r.section_alternatives())
    assert len(choices) == 2
    for m in choices:
        assert not any(mask.any() for mask in errors(m, vs))
    assert sorted(round(m.render("front", 96)[0][42, 25]) for m in choices) == [-16, 17]
    assert not r.report["sections"]["selected"]


def test_color_assignment(tmp_path):
    vs = scene()
    r = reconstruct(vs, size=96, aligned=True, model=None, color=True)
    assert r.report["sections"]["method"] == "pigment"
    assert r.report["sections"]["palette"]
    assert len(list(r.section_alternatives())) == 0
    r.save(tmp_path / "out.glb", unlit=True)
    m = Mesh.load(tmp_path / "out.glb")
    assert abs(m.render("front", 96)[0][42, 25] + 16) < 0.001
    assert len(np.unique(m.colors, axis=0)) == 2


def test_color_contradiction():
    vs = scene()
    vs[0].rgb[30:44, 20:32] = [120, 165, 98]
    with pytest.raises(ValueError, match="detail|pigment"):
        footprints(vs)


def test_height():
    boxes, method = footprints(scene(False, True))
    assert len(boxes) == 1 and method == "one_to_one_height"


def test_hidden_extension():
    vs = scene(False)
    vs[0].mask[24, 40] = True
    vs[1].mask[24, 55] = True
    with pytest.raises(ValueError, match="Extra geometry"):
        footprints(vs)


def test_occluded_height_from_pigment():
    vs = scene()
    tone = np.array([62, 81, 194])
    for v in vs:
        if v.name == "top":
            v.rgb[53:65, 20:32] = tone
        if v.name == "front":
            v.rgb[36:68, 20:32] = tone
        if v.name == "left":
            v.rgb[36:68, 53:65] = tone
    choices, mode = footprints(vs)
    assert mode == "pigment"
    assert [36, 68, 20, 32, 53, 65] in choices[0]


def test_touching_runs():
    from viewsculpt.geometry.matching import bands

    v = scene(False, True)[0]
    v.mask[26:68, 32:60] = True
    _, runs = bands(v)
    assert runs == [(20, 32, 9), (32, 74, 26)]


def test_edge_contact_is_not_a_solid_assignment():
    vs = scene(False, True)
    for v in vs:
        if v.name == "top":
            continue
        mask = v.mask[:, ::-1] if v.name in ("back", "right") else v.mask
        lo, hi = (32, 60) if v.name in ("front", "back") else (32, 53)
        mask[26:68, lo:hi] = True
        v.rgb[mask[:, ::-1] if v.name in ("back", "right") else mask] = [120, 165, 98]
    with pytest.raises(ValueError, match="Touching runs"):
        footprints(vs)

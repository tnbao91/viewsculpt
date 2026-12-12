import json
import struct

import numpy as np
import pytest
import trimesh
from research_geometry import reconstruct

from viewsculpt import Mesh, Result, View
from viewsculpt.appearance.albedo import solve
from viewsculpt.refinement.refine import paint


def sphere(light):
    o = trimesh.creation.icosphere(subdivisions=4, radius=0.8)
    m = Mesh(o.vertices, o.faces)
    views = []
    for k in ["front", "left", "back", "right", "top"]:
        z, n = m.render(k, 128)
        if light == "fixed":
            from viewsculpt.inputs.images import ROT

            n = n @ ROT[k]
        gain = (
            0.45 + 0.55 * np.maximum(0, n @ [0.68, -0.44, 0.58])
            if light
            else np.ones_like(z)
        )
        views.append(
            View(k, np.uint8(gain[..., None] * [185, 132, 92]), np.isfinite(z))
        )
    return m, views


def test_fit_on_held_patches():
    m, views = sphere(True)
    rgb, info = solve(m.vertices * 64, m.faces, views)
    assert info["selected"] and info["after"] < 0.03
    assert np.mean(abs(rgb.astype(float) - [185, 132, 92])) < 4


@pytest.mark.parametrize("lighting", [None, "fixed"])
def test_no_camera_light(lighting):
    m, views = sphere(lighting)
    rgb, info = solve(m.vertices * 64, m.faces, views)
    assert rgb is None and not info["selected"]


def test_lit_export(tmp_path):
    m, views = sphere(None)
    rgb = paint(m.vertices * 64, m.faces, views)
    p = Result(Mesh(m.vertices, m.faces, rgb), {"albedo": {}}).save(tmp_path / "m.glb")
    b = p.read_bytes()
    doc = json.loads(b[20 : 20 + struct.unpack_from("<I", b, 12)[0]])
    assert "KHR_materials_unlit" not in doc.get("extensionsUsed", [])
    assert doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] == 0
    np.testing.assert_array_equal(Mesh.load(p).colors, rgb)


def test_require_alignment():
    _, vs = sphere(True)
    with pytest.raises(ValueError, match="Albedo"):
        reconstruct(vs, size=128, model=None, estimate_albedo=True)

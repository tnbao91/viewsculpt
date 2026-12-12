import json
import struct

import numpy as np
import pytest
import trimesh

from viewsculpt import Mesh, Result


def test_unlit_all_levels(tmp_path):
    base = trimesh.creation.icosphere(subdivisions=3)
    ramp = np.arange(len(base.vertices)).astype(np.uint8)
    rgb = np.column_stack((ramp, 255 - ramp, np.roll(ramp, 10)))
    mesh = Mesh(base.vertices, base.faces, rgb)
    path = Result(mesh, {}).save(tmp_path / "test.glb", unlit=True)
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + size])
    prim = doc["meshes"][0]["primitives"][0]
    assert "KHR_materials_unlit" in doc["materials"][prim["material"]]["extensions"]
    acc = doc["accessors"][prim["attributes"]["COLOR_0"]]
    assert acc["componentType"] == 5123 and acc["normalized"]
    offset = 28 + size + doc["bufferViews"][acc["bufferView"]]["byteOffset"]
    raw = np.frombuffer(data, "<u2", count=4 * len(ramp), offset=offset).reshape(-1, 4)
    assert raw[128, 0] == 14146 and raw[1, 0] == 20 and np.all(raw[:, 3] == 65535)
    loaded = Mesh.load(path)
    np.testing.assert_array_equal(loaded.colors, rgb)
    np.testing.assert_array_equal(loaded.faces, base.faces)
    np.testing.assert_allclose(loaded.vertices, base.vertices)


def test_unlit_requires_color(tmp_path):
    base = trimesh.creation.box()
    with pytest.raises(ValueError, match="vertex colors"):
        Mesh(base.vertices, base.faces).save(tmp_path / "bad.glb", unlit=True)

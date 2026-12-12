import json

import numpy as np
import pytest
import trimesh
from PIL import Image
from test_registration import box

import viewsculpt
from viewsculpt import Mesh, prepare, reconstruct
from viewsculpt.cli import main
from viewsculpt.fusion.sweep import compete


def test_reject_box_and_partial_inputs():
    data = box()
    with pytest.raises(ValueError, match="opening"):
        reconstruct(data, aligned=True, size=80, fusion="sweep")
    with pytest.raises(ValueError, match="aligned"):
        reconstruct({"front": data["front"]}, size=80, fusion="sweep")
    vs = prepare(data, 80, aligned=True)
    prior = (None, None, [], {})
    assert compete(vs, prior) is prior
    assert compete(vs, None) is None


def fixture():
    t = trimesh.creation.torus(
        major_radius=0.566, minor_radius=0.11, major_sections=144, minor_sections=48
    )
    t.apply_transform(trimesh.transformations.rotation_matrix(0.49, [1, 2, -1]))
    m = Mesh(t.vertices, t.faces)
    inputs = {}
    for k in ["front", "left", "back", "right", "top"]:
        z, n = m.render(k, 128)
        v = 80 + 130 * np.maximum(0, n @ np.array([0.45, 0.72, 0.5]))
        inputs[k] = Image.fromarray(
            np.dstack([v, v, v, 255 * np.isfinite(z)]).astype("uint8")
        )
    return inputs


def test_sweep_cli_cpu(tmp_path, monkeypatch):
    pytest.importorskip("igl")
    monkeypatch.setattr(
        viewsculpt, "predict", lambda *args: pytest.fail("prediction in sweep")
    )
    data = fixture()
    args = [
        "build",
        str(tmp_path / "front.png"),
        "--size",
        "128",
        "--fusion",
        "sweep",
        "--aligned",
        "--color",
        "-o",
        str(tmp_path / "export.glb"),
    ]
    for k, p in data.items():
        file = tmp_path / (k + ".png")
        p.save(file)
        if k != "front":
            args.extend(["--" + k, str(file)])
    main(args)
    r = json.loads((tmp_path / "export.json").read_text())
    assert r["normal_views"] == r["depth_views"] == []
    assert r["sweep"]["paths"] == 1 and min(r["sweep"]["iou"]) >= 0.98
    m = Mesh.load(tmp_path / "export.glb")
    assert m.colors is not None
    t = trimesh.Trimesh(m.vertices, m.faces, process=False)
    assert t.is_volume and t.body_count == 1 and t.euler_number == 0
    assert all(np.diff(r["sweep"]["scores"]) < 0)


def test_unrelated_view_rejected():
    pytest.importorskip("igl")
    data = fixture()
    data["right"] = np.roll(np.array(data["right"]), 9, axis=1)
    with pytest.raises(ValueError, match="sweep"):
        reconstruct(data, size=128, aligned=True, fusion="sweep")

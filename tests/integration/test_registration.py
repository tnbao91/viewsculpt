import json

import numpy as np
import pytest
from PIL import Image

import viewsculpt
from viewsculpt import prepare, reconstruct, register_views
from viewsculpt.cli import main
from viewsculpt.inputs.images import ROT


def box(bottom=False):
    y, x = np.indices((80, 80))
    data = {}
    for k, r in ROT.items():
        if k == "bottom" and not bottom:
            continue
        u, v, _ = r @ [3, -2, 4]
        w, h, _ = abs(r) @ [17, 19, 12]
        m = (abs(x - 39.5 - u) < w) & (abs(y - 39.5 + v) < h)
        data[k] = np.uint8(np.stack((x, y, x + y, 255 * m), 2))
    return data


@pytest.mark.parametrize("name", list(ROT))
@pytest.mark.parametrize("shift", [(-3, 4), (6, -1)])
def test_integer_shift_and_maps(name, shift):
    data = box(True)
    start = prepare(data, 80, aligned=True)
    original = next(v for v in start if v.name == name)
    normal = original.rgb.copy().astype(float)
    depth = normal.sum(2)
    original.normal = np.roll(normal, shift, (0, 1))
    original.depth = np.roll(depth, shift, (0, 1))
    original.mask = np.roll(original.mask, shift, (0, 1))
    original.rgb = np.roll(original.rgb, shift, (0, 1))
    snapshot = original.rgb.copy()
    corrected, info = register_views(reversed(start))
    assert info["applied"] and info["shifts_yx"][name] == [-shift[0], -shift[1]]
    json.dumps(info, allow_nan=False)
    assert np.array_equal(original.rgb, snapshot)
    result = next(v for v in corrected if v.name == name)
    m = data[name][:, :, 3] > 0
    assert np.array_equal(result.mask, m)
    assert np.array_equal(result.rgb[m], data[name][m, :3])
    assert np.array_equal(result.normal[m], normal[m])
    assert np.array_equal(result.depth[m], depth[m])
    assert not register_views(corrected)[1]["applied"]


def test_independent_shifts_are_consistent():
    data = box()
    shifts = {
        "front": [2, 1],
        "back": [-3, -4],
        "left": [5, -3],
        "right": [0, 4],
        "top": [1, -4],
    }
    result, _ = register_views(
        prepare(
            {k: np.roll(a, shifts[k], (0, 1)) for k, a in data.items()},
            80,
            aligned=True,
        )
    )
    m = {v.name: v.mask for v in result}
    assert np.array_equal(m["front"], m["back"][:, ::-1])
    assert np.array_equal(m["left"], m["right"][:, ::-1])
    assert np.array_equal(m["front"].any(0), m["top"].any(0))
    assert np.array_equal(m["left"].any(0), m["top"].any(1))
    assert np.array_equal(m["front"].any(1), m["left"].any(1))


def test_shared_translation_preserved():
    views = prepare(box(), 80, aligned=True)
    moved, info = register_views(views)
    assert not info["applied"]
    for a, b in zip(views, moved, strict=True):
        assert np.array_equal(a.mask, b.mask) and a is not b


def test_scale_stops_before_inference(monkeypatch):
    def fail(*args):
        pytest.fail("prediction should not run")

    monkeypatch.setattr(viewsculpt, "predict", fail)
    data = box()
    data["top"][..., 3][:, :31] = 0
    with pytest.raises(ValueError, match="scale"):
        reconstruct(data, size=80, model="fake", auto_align=True)


def test_contradictory_pairs():
    data = box()
    data["right"][40:50, 30:40, 3] = 0
    with pytest.raises(ValueError, match="Opposite"):
        register_views(prepare(data, 80, aligned=True))


def test_incompatible_hull():
    data = box()
    data["top"][35:42, :, 3] = 0
    with pytest.raises(ValueError, match="projections"):
        register_views(prepare(data, 80, aligned=True))


def test_missing_or_duplicate():
    views = prepare(box(), 80, aligned=True)
    for bad in (views[:-1], views + views[:1]):
        with pytest.raises(ValueError, match="requires"):
            register_views(bad)


def test_cut_margin():
    vs = prepare(box(), 80, aligned=True)
    vs[0].mask[:, 0] = True
    with pytest.raises(ValueError, match="margin"):
        register_views(vs)


def test_invalid_map():
    vs = prepare(box(), 80, aligned=True)
    vs[0].normal = np.full((80, 80, 3), np.nan)
    with pytest.raises(ValueError, match="Invalid array"):
        register_views(vs)


def test_invalid_shift():
    vs = prepare(box(), 80, aligned=True)
    vs[0].mask = np.roll(vs[0].mask, 12, axis=0)
    with pytest.raises(ValueError, match="Excessive"):
        register_views(vs)


def test_cli_and_default(tmp_path, capsys):
    data = box()
    old = reconstruct(data, size=80, model=None, steps=0, aligned=True)
    assert "registration" not in old.report
    data["top"] = np.roll(data["top"], (1, 4), (0, 1))
    args = ["build", str(tmp_path / "front.png")]
    for k, a in data.items():
        Image.fromarray(a).save(tmp_path / f"{k}.png")
        if k != "front":
            args.extend(["--" + k, str(tmp_path / f"{k}.png")])
    main(
        [
            *args,
            "--auto-align",
            "--cpu",
            "--size",
            "80",
            "--steps",
            "0",
            "-o",
            str(tmp_path / "fixed.glb"),
        ]
    )
    info = json.loads(capsys.readouterr().out)
    assert info["aligned"] and info["registration"]["shifts_yx"]["top"] == [-1, -4]
    m = viewsculpt.Mesh.load(tmp_path / "fixed.glb")
    np.testing.assert_allclose(m.vertices, old.mesh.vertices, atol=1e-6)
    assert np.array_equal(m.faces, old.mesh.faces)

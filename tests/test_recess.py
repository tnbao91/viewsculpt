import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, prepare, recess
from viewsculpt.images import View


def test_wall_integration():
    # Constant wall tangent yields one pixel of normal depth per sin(pitch)
    angle = np.deg2rad(20)
    beta = np.deg2rad(35)
    normals = np.r_[
        -angle,
        -angle,
        -angle,
        beta,
        np.repeat(np.pi / 2 - angle, 4),
        beta,
        -angle,
        -angle,
        -angle,
        -angle,
    ]
    profile = 90 + 110 * np.cos(normals - beta)
    expected = 4 / np.sin(angle) + 2 * (np.tan(beta) * np.cos(angle) + np.sin(angle))
    depth, last = recess.integrate(angle, profile, 90)
    assert depth == pytest.approx(expected)
    assert last == 8
    assert recess.integrate(0, profile, 90) is None
    assert recess.integrate(angle, np.full(18, 140), 90) is None
    assert recess.integrate(angle, profile[:8], 90) is None


def test_no_inset():
    with pytest.raises(ValueError, match="Requires five"):
        recess.detect([])
    vs = [
        View(k, np.full((192, 192, 3), 120), np.ones((192, 192), bool))
        for k in ["front", "left", "right", "back", "top"]
    ]
    with pytest.raises(ValueError, match="No unambiguous"):
        recess.detect(vs)


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Needs archived five views"
)
def test_recess(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from body_build import verify
    from edge49_case import dst, images

    for t in ["radio", "deep", "shallow", "raised", "pad"]:
        with pytest.raises(ValueError):
            recess.detect(prepare(images(t), 192, aligned=True))
    vs = prepare(images("console"), 192, aligned=True)
    m = Mesh.load(dst / "console.glb")
    x = m.vertices.copy()
    b, info = recess.refine(m, vs)
    assert info["selected"] and 11 < info["depth"] < 15
    assert abs(b.render("front", 192)[0][85, 96]) < 2
    np.testing.assert_array_equal(x, m.vertices)
    assert verify(b, 2)["pairs"] == 0
    for first, last in zip(recess.errors(m, vs), recess.errors(b, vs)):
        assert not (last & ~first).any()

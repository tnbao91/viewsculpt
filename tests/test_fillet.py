import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, fillet, prepare
from viewsculpt.contour import errors


def test_unsupported_fillet_views():
    with pytest.raises(ValueError, match="five"):
        fillet.detect(None, [])


def test_no_fillet_on_uniform_image():
    for n in [96, 192]:
        g = np.full((n, n), 170.0)
        assert not list(fillet.edges(g, g > 0))


@pytest.mark.skipif(
    os.getenv("VIEWSCULPT_BENCH") != "1", reason="Needs archived panels"
)
def test_fillet_transfer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from body_build import verify
    from fillet53_run import images, previous, truth

    for t in ["deck", "raised", "low", "thin"]:
        with pytest.raises(ValueError):
            fillet.detect(
                Mesh.load(previous / f"{t}.glb"), prepare(images(t), 192, aligned=True)
            )
    m = Mesh.load(previous / "loft.glb")
    old = m.vertices.copy()
    vs = prepare(images("loft"), 192, aligned=True)
    obj, p = fillet.refine(m, vs[::-1])
    assert p["selected"] and p["depth_ambiguous"] and not p["plain"]
    assert p["photo_after"] < p["photo_before"]
    np.testing.assert_array_equal(m.vertices, old)
    np.testing.assert_array_equal(m.faces, obj.faces)
    assert verify(obj, 2)["pairs"] == 0
    assert all(not (y & ~x).any() for x, y in zip(errors(m, vs), errors(obj, vs)))
    a, b, c = [q.render("front", 192)[0][89, 76] for q in (m, obj, truth("loft"))]
    assert abs(b - c) < abs(a - c)


@pytest.mark.skipif(os.getenv("VIEWSCULPT_BENCH") != "1", reason="Needs archived trays")
def test_ambiguous_trays(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from fillet53_run import images, truth

    a, b = [prepare(images(t), 192, aligned=True) for t in ("tray", "shallow")]
    for v, w in zip(a, b, strict=True):
        np.testing.assert_array_equal(v.rgb, w.rgb)
        np.testing.assert_array_equal(v.mask, w.mask)
    assert (
        abs(
            truth("tray").render("front", 192)[0][96, 96]
            - truth("shallow").render("front", 192)[0][96, 96]
        )
        > 3.9
    )

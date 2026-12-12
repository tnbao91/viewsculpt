import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, keybed, prepare
from viewsculpt.images import View


def test_reject_wrong_cameras():
    with pytest.raises(ValueError, match="five"):
        keybed.detect(None, [])


def test_no_pocket_on_smooth_or_empty_images():
    vs = [
        View(name, np.full((192, 192, 3), 150), np.ones((192, 192), bool))
        for name in ("front", "back", "left", "right", "top")
    ]
    for visible in [True, False]:
        for v in vs:
            v.mask[:] = visible
        with pytest.raises(ValueError, match="No isolated"):
            keybed.detect(None, vs)


@pytest.mark.skipif(
    os.getenv("VIEWSCULPT_BENCH") != "1", reason="Needs archived clay images"
)
def test_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from body_build import verify
    from keys51_run import dst, images

    from viewsculpt.contour import errors

    for t in ["thin", "surface", "radio", "raised", "low", "flush"]:
        m = Mesh.load(dst / f"{t}-before.glb")
        with pytest.raises(ValueError):
            keybed.refine(m, prepare(images(t), 192, aligned=True))
    m = Mesh.load(dst / "pad-before.glb")
    original = m.vertices.copy()
    vs = prepare(images("pad"), 192, aligned=True)
    b, p = keybed.refine(m, vs)
    assert p["selected"] and p["depth_ambiguous"]
    assert len(p["button_shifts"]) == 4 and np.ptp(p["button_shifts"]) < 0.4
    assert p["photo_after"] < p["photo_before"]
    assert verify(b, 2)["pairs"] == 0
    np.testing.assert_array_equal(m.vertices, original)
    np.testing.assert_array_equal(m.faces, b.faces)
    for e, f in zip(errors(m, vs), errors(b, vs)):
        assert not (f & ~e).any()


@pytest.mark.skipif(
    os.getenv("VIEWSCULPT_BENCH") != "1",
    reason="Needs a controller with a protruding lower bar",
)
def test_side_support(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from keys51_run import dst, images

    views = prepare(images("dual"), 192, aligned=True)
    m = Mesh.load(dst / "dual-before.glb")
    _, info = keybed.refine(m, views)
    assert info["selected"] and info["support"] == "left"
    # Simulate an occlusion spanning the same rows in the side camera.
    next(v for v in views if v.name == "left").mask[60:80, 120] = True
    with pytest.raises(ValueError, match="orthogonal"):
        keybed.refine(m, views)

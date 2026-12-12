"""Distinguish wall relief from tube occlusion using the original views."""

import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, wall
from viewsculpt.images import prepare

pytestmark = pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Needs audit GLBs"
)


@pytest.mark.parametrize("tag", ["groove", "ridge", "case"])
def test_relief(monkeypatch, tag):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "bench"))
    from wall_case import model, out, pics

    from viewsculpt import grip

    m = Mesh.load(
        out.parent / "grip/release/case.glb" if tag == "case" else out / f"{tag}.glb"
    )
    vs = prepare(pics(model(tag)), 192, aligned=True)
    a = grip.fit(m, vs)[3]
    if tag != "case":
        with pytest.raises(ValueError, match="Wall detail"):
            wall.refine(m, vs, a)
        return
    b, info = wall.refine(m, vs, a)
    np.testing.assert_array_equal(b.faces, m.faces)
    assert info["photo_after"] < info["photo_before"]
    assert np.all(np.array(info["mask_after"]) <= info["mask_before"])
    y = b.vertices[:, 1]
    target = model(tag)
    z = target.render("front", 192)[0]

    def error(mesh):
        d = mesh.render("front", 192)[0]
        mask = np.isfinite(z) & np.isfinite(d)
        return np.abs(d[mask] - z[mask]).mean()

    assert error(b) < error(m)
    assert np.isfinite(y).all()

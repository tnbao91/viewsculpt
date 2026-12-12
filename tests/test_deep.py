"""Evidence required for reconstruction of a deep opening with attachments."""

import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, basin, deep
from viewsculpt.images import View, prepare


def views():
    y, x = np.indices((160, 160))
    wall = (abs(x - 79.5) < 38) & (abs(y - 79.5) < 48)
    disk = np.hypot(x - 79.5, y - 79.5) < 38
    disk |= (x > 100) & (x < 148) & (abs(y - 79.5) < 6)
    return [
        View(key, None, wall.copy()) for key in ("front", "back", "left", "right")
    ] + [View("top", None, disk)]


def test_ignore_attachment():
    np.testing.assert_allclose(deep.body(views()), [79.5, 79.5, 38], atol=0.15)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_require_unbroken_body(index):
    v = views()
    v[index].mask[80, 80] = False
    with pytest.raises(ValueError):
        deep.body(v)


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Needs paired baseline mesh"
)
def test_recover_handle(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "bench"))
    from handle_case import model, pics

    target = model("cup")
    m = Mesh.load(root / "audit/handle/cup.glb")
    v = prepare(pics(target), 192, aligned=True)
    b, info = basin.solve(m, v)
    assert info["method"] == "deep"
    assert (
        abs(b.render("top", 192)[0][100, 80] - target.render("top", 192)[0][100, 80])
        < 2
    )
    for name in ["front", "back", "left", "right", "bottom"]:
        np.testing.assert_allclose(
            m.render(name, 192)[0], b.render(name, 192)[0], atol=0.05
        )
    v[-1].rgb[:] = 130
    with pytest.raises(ValueError):
        deep.recover(m, v)

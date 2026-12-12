"""Guard visible silhouettes and preserve mesh connectivity."""

import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, imprint
from viewsculpt.fairing import pin
from viewsculpt.images import View, prepare


def test_pin_local_silhouette():
    v = np.array(
        [
            [-0.8, -0.6, 0],
            [-0.3, -0.6, 0],
            [-0.55, 0.6, 0],
            [0.3, -0.5, 0],
            [0.8, -0.5, 0],
            [0.55, 0.5, 0],
        ]
    )
    m = Mesh(v, np.array([[0, 1, 2], [3, 4, 5]]))
    mask = np.isfinite(m.render("front", 64)[0])
    view = View("front", np.zeros((64, 64, 3)), mask)
    trial = v.copy()
    trial[0, 0] -= 0.15
    trial[3:, 2] += 0.1
    b = pin(m, Mesh(trial, m.faces), [view])
    np.testing.assert_allclose(b.vertices[:3], v[:3], atol=1e-7)
    np.testing.assert_allclose(b.vertices[3:], trial[3:], atol=1e-7)
    np.testing.assert_array_equal(np.isfinite(b.render("front", 64)[0]), mask)


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Uses archived GLBs"
)
@pytest.mark.parametrize("tag", ["slot", "lean"])
def test_fairing_transfer(monkeypatch, tag):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from tilt_case import model, out, pics
    from tilt_region import profile

    gt = model(tag)
    vs = prepare(pics(tag, gt), 192, aligned=True)
    m = Mesh.load(out / f"release/{tag}.glb")
    raw = Mesh.load(out / f"release/{tag}-before.glb")
    result, info = imprint.refine(raw, vs)
    assert info["fairing"]
    np.testing.assert_array_equal(result.faces, m.faces)
    truth = profile(gt, tag)
    assert (
        abs(profile(result, tag) - truth).mean() < abs(profile(m, tag) - truth).mean()
    )
    for view in vs:
        a, b = [np.isfinite(obj.render(view.name, 192)[0]) for obj in (m, result)]
        assert not ((a == view.mask) & (b != view.mask)).any()

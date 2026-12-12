"""Signed surface profiles must be consistent with multiple photographs."""

import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, imprint
from viewsculpt.images import prepare


@pytest.mark.parametrize("power", [-7.0, 2.0, 4.0])
@pytest.mark.parametrize("amp", [-4.0, 4.0])
@pytest.mark.parametrize("angle", [None, -0.62, 0.79])
def test_height_gradient(power, amp, angle):
    q = [3.0, 1.0, 7.0, 12.0, power, amp]
    if angle is not None:
        q.insert(5, angle)
    u = np.linspace(-9, 12, 50)
    y = np.linspace(-12, 9, 50)
    f, g, h = imprint.profile(q, u, y)
    assert np.sign(f[20]) == np.sign(amp)
    for expected, a, b in [(g, 1e-5, 0), (h, 0, 1e-5)]:
        d = (
            imprint.profile(q, u + a, y + b)[0] - imprint.profile(q, u - a, y - b)[0]
        ) / 2e-5
        np.testing.assert_allclose(d, expected, atol=1e-7)


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Needs paired GLBs"
)
def test_painted_control(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "bench"))
    from inset_case import model, out, pics

    images = [pics(t, model(t)) for t in ["dimple", "paint"]]
    for data in images:
        vs = prepare(data, 192, aligned=True)
        assert len(vs) == 5
    np.testing.assert_array_equal(
        np.asarray(images[0]["right"])[65:108, 82:135, :3],
        np.asarray(images[1]["right"])[65:108, 82:135, :3],
    )
    _, decision = imprint.refine(Mesh.load(out / "paint.glb"), vs)
    assert decision["amplitude"] == 0 and decision["smooth_support"] == ["back"]
    with pytest.raises(ValueError, match="Five views needed"):
        imprint.refine(
            Mesh.load(out / "paint.glb"), [v for v in vs if v.name != "back"]
        )
    obj, info = imprint.refine(
        Mesh.load(out / "dimple.glb"), prepare(images[0], 192, aligned=True)
    )
    assert (
        info["amplitude"] < 0
        and info["gains"]["back"] > 60
        and np.isfinite(obj.vertices).all()
    )


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Needs exported baselines"
)
@pytest.mark.parametrize("tag", ["ridge", "slant"])
def test_relief_transfer(monkeypatch, tag):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "bench"))
    from inset_case import model, out, pics
    from inset_region import profile

    m = Mesh.load(out / f"release/{tag}.glb")
    ref = model(tag)
    vs = prepare(pics(tag, ref), 192, aligned=True)
    b, info = imprint.refine(m, vs)
    assert info["selected"]
    if tag == "slant":
        assert abs(info["angle_rad"] - 0.38) < 0.1
    truth = profile(ref, tag)
    assert np.mean(abs(profile(b, tag) - truth)) < np.mean(abs(profile(m, tag) - truth))
    for v in vs:

        def mismatch(obj):
            return np.count_nonzero(np.isfinite(obj.render(v.name, 192)[0]) ^ v.mask)

        assert mismatch(b) <= mismatch(m)

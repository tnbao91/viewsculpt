import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import reconstruct, well
from viewsculpt.images import prepare


@pytest.mark.parametrize("v", [0, -0.2, 1, 1.2, float("nan")])
def test_invalid_depth(v):
    with pytest.raises(ValueError, match="cavity_fraction"):
        reconstruct({}, fusion="clay", cavity_fraction=v)


def test_flat_lid():
    with pytest.raises(ValueError, match="vertical lip"):
        well.opening(
            np.full((128, 128), 178.0), 64, 64, 48, np.array([-55, 50, 90, 88])
        )


@pytest.mark.skipif(os.environ.get("VIEWSCULPT_BENCH") != "1", reason="archived meshes")
def test_depth_ambiguity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from well47_case import Mesh, baseline, model, pics

    low, high = model("low"), model("high")
    a, b = pics(low), pics(high)
    for name in a:
        np.testing.assert_array_equal(np.asarray(a[name]), np.asarray(b[name]))
    vs = prepare(a, 192, aligned=True)
    m = Mesh.load(baseline("low"))
    for fraction, target in ((None, low), (0.236, high)):
        obj, info = well.refine(m, vs, fraction)
        assert not info["depth_observed"]
        assert info["selected"]
        assert (
            abs(
                obj.render("top", 192)[0][96, 96] - target.render("top", 192)[0][96, 96]
            )
            < 3
        )
        for name in a:
            np.testing.assert_array_equal(
                np.isfinite(obj.render(name, 192)[0]),
                np.isfinite(m.render(name, 192)[0]),
            )

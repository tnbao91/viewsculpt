import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, curve
from viewsculpt.images import prepare


def test_implicit_gradient():
    rng = np.random.default_rng(54)
    a = np.r_[0.6, 39.0, 1.0, 23.0, rng.normal(size=8), 7.0, rng.normal(size=7)]
    p = rng.uniform(-59, 59, (150, 3))
    distance, grad = curve.differential(p, a)
    np.testing.assert_allclose(distance, curve.field(p, a), atol=1e-10)
    approx = np.column_stack(
        [
            (curve.field(p + d, a) - curve.field(p - d, a)) / 2e-5
            for d in 1e-5 * np.eye(3)
        ]
    )
    np.testing.assert_allclose(grad, approx, atol=2e-7)


@pytest.mark.skipif(os.environ.get("VIEWSCULPT_BENCH") != "1", reason="archived meshes")
@pytest.mark.parametrize("tag", ["wave", "reverse", "tab"])
def test_loop(monkeypatch, tag):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from curve48_case import baseline, model, pics, verify
    from hidden_score import distances, probes

    m = Mesh.load(baseline(tag))
    gt = model(tag)
    vs = prepare(pics(gt), 192, aligned=True)
    if tag == "tab":
        with pytest.raises(ValueError):
            curve.refine(m, vs)
        return
    b, info = curve.refine(m, vs)
    assert verify(b, 0)["pairs"] == 0
    assert info["local_before"] > info["local_after"]
    assert np.all(np.array(info["mask_after"]) <= info["mask_before"])
    p, _ = probes(gt, 91671, 30000)
    assert distances(b, p).mean() < 0.5 * distances(m, p).mean()

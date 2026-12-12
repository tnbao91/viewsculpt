import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import junction
from viewsculpt.images import prepare
from viewsculpt.mesh import Mesh
from viewsculpt.surface import conflicts


def test_skip_solid():
    m = Mesh(np.zeros((4, 3)), np.zeros((4, 3), dtype=int))
    with pytest.raises(ValueError, match="single loop"):
        junction.refine(m, [])


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Requires archived test meshes"
)
@pytest.mark.parametrize("tag", ["ridge", "groove", "jug"])
def test_attachment(monkeypatch, tag):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from hidden_score import distances
    from join45_case import baseline, model, pics
    from join45_region import regions

    gt = model(tag)
    m = Mesh.load(baseline(tag))
    vs = prepare(pics(gt), 192, aligned=True)
    b, report = junction.refine(m, vs)
    assert report["selected"]
    np.testing.assert_array_equal(b.faces, m.faces)
    assert not len(conflicts(b.vertices, b.faces)[0])
    for mask in regions(tag, gt.vertices):
        p = gt.vertices[mask]
        assert distances(b, p).mean() < distances(m, p).mean()
    for v in vs:
        old, new = [np.isfinite(obj.render(v.name, 192)[0]) for obj in (m, b)]
        assert not ((old == v.mask) & (new != v.mask)).any()

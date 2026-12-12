import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import reattach
from viewsculpt.images import prepare
from viewsculpt.mesh import Mesh
from viewsculpt.surface import conflicts


def test_skip_solid():
    m = Mesh(np.zeros((4, 3)), np.zeros((4, 3), dtype=int))
    with pytest.raises(ValueError, match="single loop"):
        reattach.refine(m, [])


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Requires archived test meshes"
)
@pytest.mark.parametrize("tag", ["loop", "taper", "flare"])
def test_attachment(monkeypatch, tag):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from hidden_score import distances
    from patch46_case import baseline, model, pics
    from patch46_region import regions

    gt = model(tag)
    m = Mesh.load(baseline(tag))
    vs = prepare(pics(gt), 192, aligned=True)
    b, report = reattach.refine(m, vs)
    assert report["selected"]
    assert len(b.faces) == 2 * len(b.vertices)
    assert report["photo_after"] < report["photo_before"]
    assert not len(conflicts(b.vertices, b.faces)[0])
    for mask in regions(tag, gt.vertices):
        p = gt.vertices[mask]
        assert distances(b, p).mean() < distances(m, p).mean()
    for v in vs:
        old, new = [np.isfinite(obj.render(v.name, 192)[0]) for obj in (m, b)]
        assert (new != v.mask).sum() <= (old != v.mask).sum()


def test_variable_section():
    from viewsculpt.grip import field

    a = [0, 0, 40, 0, 0, 20, 6]
    p = np.array([[40.0, 20, 6], [40.0, -20, 6], [60.0, 0, 6]])
    np.testing.assert_allclose(field(p, a), 0)
    np.testing.assert_allclose(field(p, [*a, 1]), [-1, 1, 0])
    np.testing.assert_allclose(field(p, [*a, 1, 2, 40]), [-3, -1, 0], atol=4e-5)

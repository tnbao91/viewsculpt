import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, contour, prepare
from viewsculpt.images import View


def test_unpaired():
    f = np.array([[0, 1, 2], [2, 1, 3]])
    with pytest.raises(ValueError, match="Nonmanifold"):
        contour.pairs(f)


def test_signs():
    import trimesh

    s = trimesh.creation.icosphere(subdivisions=2, radius=10)
    v, f = np.asarray(s.vertices), np.asarray(s.faces)
    mask = np.zeros((65, 65), bool)
    mask[32, 43] = True
    wrong = mask.copy()
    wrong[32, 41] = True
    _, _, d, shift = contour.match(
        v, f, contour.pairs(f), View("front", None, mask), wrong
    )
    assert len(shift) == 2
    assert shift[0] < 0 < shift[1]
    assert np.all(d[:, 0] > 0.9)


@pytest.mark.skipif(
    os.environ.get("VIEWSCULPT_BENCH") != "1", reason="Needs archived images"
)
def test_contour(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from body_build import verify
    from edge49_case import images, out

    a = Mesh.load(out / "cow.glb")
    vs = prepare(images("cow"), 192, aligned=True)
    v = a.vertices.copy()
    b, info = contour.refine(a, vs)
    assert info["selected"] and info["photo_after"] < info["photo_before"]
    np.testing.assert_array_equal(a.faces, b.faces)
    np.testing.assert_array_equal(a.vertices, v)
    assert verify(b, None)["pairs"] == 0
    old, new = contour.errors(a, vs), contour.errors(b, vs)
    assert sum(q.sum() for q in new) < 0.75 * sum(q.sum() for q in old)
    for first, last in zip(old, new):
        assert not (last & ~first).any()

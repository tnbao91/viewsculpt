import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import Mesh, partition, prepare
from viewsculpt.contour import errors


def test_unsupported_partition():
    with pytest.raises(ValueError, match="five"):
        partition.detect(None, [])


def test_flat_patch():
    g = np.full((192, 192), 155.0)
    assert not list(partition.openings(g, g > 0))
    assert not list(partition.ribs(g, [38, 143, 47, 155]))
    assert np.ptp(partition.restore(g)) < 1e-8


@pytest.mark.skipif(
    os.getenv("VIEWSCULPT_BENCH") != "1", reason="Requires paired clay inputs"
)
def test_partition_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from rib54_run import dst, images, previous

    for t in ["stub", "thin", "frame", "blur-deck"]:
        m = Mesh.load(
            dst / f"{t}-before.glb"
            if t in ("stub", "blur-deck")
            else previous / f"{t}.glb"
        )
        with pytest.raises(ValueError):
            partition.detect(m, prepare(images(t), 192, aligned=True))


@pytest.mark.skipif(
    os.getenv("VIEWSCULPT_BENCH") != "1", reason="Requires paired clay inputs"
)
@pytest.mark.parametrize(
    "t,n,view",
    [
        ("bin", 1, "front"),
        ("pair", 2, "front"),
        ("flank", 1, "left"),
        ("blur-locker", 1, "front"),
    ],
)
def test_partition_transfer(monkeypatch, t, n, view):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from body_build import verify
    from rib54_run import dst, images, previous, truth

    m = Mesh.load(previous / "bin.glb" if t == "bin" else dst / f"{t}-before.glb")
    vs = prepare(images(t), 192, aligned=True)
    old = m.vertices.copy()
    obj, p = partition.refine(m, vs[::-1])
    assert p["selected"] and p["view"] == view and p["depth_ambiguous"]
    assert len(p["parts"]) == n
    np.testing.assert_array_equal(m.vertices, old)
    assert verify(obj, 2)["pairs"] == 0
    assert all(not (y & ~x).any() for x, y in zip(errors(m, vs), errors(obj, vs)))
    a, b, c, d = p["box"]
    z, za, zb = [
        q.render(view, 192)[0][c + 5 : d - 5, a + 5 : b - 5] for q in (truth(t), m, obj)
    ]
    assert np.mean(abs(z - zb)) < np.mean(abs(z - za))
    for x0, x1, y0, y1 in p["parts"]:
        cap = obj.render(view, 192)[0][(y0 + y1) // 2, (x0 + x1) // 2]
        assert abs(cap - np.median(zb) - p["assumed_height"]) < 0.25

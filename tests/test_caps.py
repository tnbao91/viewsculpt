import os
from pathlib import Path

import numpy as np
import pytest

from viewsculpt import caps
from viewsculpt.cap_profile import profile


def test_no_cap_without_recess():
    with pytest.raises(ValueError, match="keybed"):
        caps.refine(None, [], {"selected": False})


@pytest.mark.parametrize("part", [(45, 65, 44, 64), (7, 21, 32, 54), (48, 52, 70, 88)])
def test_unsupported_edges(part):
    with pytest.raises(ValueError):
        list(profile(np.ones((192, 192)), part))


@pytest.mark.skipif(
    os.getenv("VIEWSCULPT_BENCH") != "1", reason="Needs archived meshes"
)
def test_recessed_cap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    from body_build import verify
    from caps52_run import read, truth

    from viewsculpt.contour import errors

    m, vs, p = read("bank")
    old = m.vertices.copy()
    obj, info = caps.refine(m, vs, p)
    assert info["selected"] and info["depth_ambiguous"]
    assert info["photo_after"] < info["photo_before"]
    assert len(info["profiles"]) == 5
    assert info["profiles"][1]["viable_max"] > info["profiles"][1]["viable_min"]
    a, b, c = [q.render("front", 192)[0][81, 114] for q in (m, obj, truth("bank"))]
    assert abs(b - c) < abs(a - c)
    assert verify(obj, 2)["pairs"] == 0
    np.testing.assert_array_equal(old, m.vertices)
    np.testing.assert_array_equal(obj.faces, m.faces)
    assert all(not (y & ~x).any() for x, y in zip(errors(m, vs), errors(obj, vs)))

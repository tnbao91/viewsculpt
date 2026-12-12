"""Test interval coverage, camera exchange and independent observation checks."""

import numpy as np

from viewsculpt import correspondence as paired


def example():
    x, z = [np.zeros((100, 100), bool) for _ in range(2)]
    a, b = [np.zeros((2, 100, 100)) for _ in range(2)]
    for center, depth in [(16, 30), (49, 75), (86, 30)]:
        x[12:62, center - 4 : center + 5] = True
        a[:, 12:62, center - 4 : center + 5] = depth
    for center, depth in [(30, 53), (75, 49)]:
        z[12:62, center - 4 : center + 5] = True
        b[:, 12:62, center - 4 : center + 5] = depth
    return [(x, a), (z, b)], np.ones_like(x)


def test_cover_and_exchange():
    data, top = example()
    expected = [(16, 30), (49, 75), (86, 30)]
    assert [(x, z) for x, z, *_ in paired.rows(data, top, 33)] == expected
    assert [(x, z) for z, x, *_ in paired.rows(data[::-1], top.T, 33)] == expected
    assert len(paired.assignments(4, 4)) == 24
    assert paired.assignments(5, 2) == []


def test_one_bad_scanline_does_not_switch_tracks(monkeypatch):
    data, top = example()
    data[0][1][:, 34] = 100 - data[0][1][:, 34]
    monkeypatch.setattr(paired, "profiles", lambda views: (data, top))
    _, _, items, report = paired.plan([])
    assert report["contacts"] == 3
    assert items[33] == items[34] == items[35]


def test_weak_lighting_or_normal_regression_veto():
    q = dict(depth=5, normal=0.3, shading=10)
    assert not paired.improves(q, dict(depth=3, normal=0.32, shading=7))
    assert not paired.improves(q, dict(depth=3, normal=0.2, shading=10))
    assert not paired.improves(q, dict(depth=7, normal=0.2, shading=7))
    assert paired.improves(q, dict(depth=5, normal=0.2, shading=8))

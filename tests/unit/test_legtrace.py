"""Cross sections with a pair of legs overlapping in the side camera."""

import numpy as np

from viewsculpt.geometry.legtrace import extend_tip, solve


def pair():
    x = np.zeros((100, 100), bool)
    z = x.copy()
    depth = np.zeros((2, 100, 100))
    for u, d in [(15, 70), (50, 20), (85, 75)]:
        x[:, u - 4 : u + 5] = True
        depth[:, :, u - 4 : u + 5] = d
    z[:, 16:25] = True
    z[:, 66:80] = True
    return [(x, depth), (z, np.zeros_like(depth))]


def test_partial_overlap():
    data = pair()
    pts = solve(data, 50)
    assert len(pts) == 3
    assert pts[0][1] < pts[2][1] and pts[1][1] == 20
    data[1][1][:, :, 66:80] = np.linspace(80, 10, 14)
    pts = solve(data, 50)
    assert pts[0][1] > pts[2][1]


def test_complementary_depth_step():
    data = pair()
    data[1][0][:, 40:49] = True
    data[0][1][:, :, 11:20] = 44
    data[0][1][0, :, 46:51] = 75
    data[0][1][1, :, 46:49] = 75
    pts = solve(data, 50)
    assert len(pts) == 4 and sum(44 < x < 56 for x, *_ in pts) == 2


def test_tip_requires_two_projections():
    field = np.full((100,) * 3, -3.0, dtype="f")
    field[45:55, 45:55, 12:80] = 3
    roof = np.zeros((100, 100), bool)
    roof[46:54, 12:86] = True
    side = roof.copy()
    side[:, 80:] = False
    data = [(np.ones_like(roof), None), (side, None)]
    orig = field.copy()
    extend_tip(field, data, roof)
    np.testing.assert_array_equal(field, orig)
    side[:] = roof
    extend_tip(field, data, roof)
    assert field[50, 50, 83] > 0 and field[:, :, 87:].max() < 0


def test_fragmented_bijective_contacts(monkeypatch):
    from viewsculpt import legtrace

    m = np.zeros((100, 100), bool)
    d = np.zeros((2, 100, 100))
    for x in [20, 50, 80]:
        m[12:56, x - 3 : x + 4] = True
        d[:, 12:56, x - 3 : x + 4] = x
    data = [(m, d)] * 2
    monkeypatch.setattr(legtrace, "profiles", lambda views: (data, np.ones_like(m)))
    assert legtrace.detect([]) is None
    assert legtrace.detect([], fragmented=True)[2]["rows"] == 44
    d[:] = 0
    assert legtrace.detect([], fragmented=True) is None

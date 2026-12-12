from types import SimpleNamespace

import numpy as np

from viewsculpt.geometry.revolution import build, consider, profile, relief, subpixel


def fixture():
    x = np.arange(128) - 63.5
    r = np.zeros(128)
    r[9:119] = 25
    r[27:72] = 22
    sides = [
        SimpleNamespace(
            name=name,
            mask=abs(x) < r[:, None],
            rgb=np.full((128, 128, 3), 120, dtype="uint8"),
        )
        for name in ("front", "left", "right", "back")
    ]
    return sides + [
        SimpleNamespace(
            name="top", mask=np.hypot(x[:, None], x) < 25, depth=np.zeros((128, 128))
        )
    ]


def test_consensus():
    vs = fixture()
    assert profile(vs)
    vs[1].mask[70, 65] = False
    assert profile(vs) is None
    vs = fixture()
    vs[-1].mask[65, 65] = False
    assert profile(vs) is None


def test_quantization():
    y = np.r_[np.round(np.arange(28) * 0.35), np.full(8, 19.0)]
    x = subpixel(y)
    assert abs(x - y).max() < 0.5
    assert np.sum(abs(np.diff(x[:28], 2))) < np.sum(abs(np.diff(y[:28], 2))) * 0.35
    assert np.all(x[28:] == 19)


def test_printed_stripe():
    sides, r, *_ = profile(fixture())
    for v in sides:
        v.rgb[:, 54:74] = [19, 42, 112]
    assert not list(relief(sides, r, []))


def test_ridge_depth_and_direction():
    vs = fixture()
    for v in vs[:-1]:
        v.rgb[:, 53] = 45
        v.rgb[:, 74] = 200
    info = []
    m = build(profile(vs), info)
    assert len(info) == 1
    z = m.render(45, 128)[0]
    assert 24 < z[50, 64] < 25.2
    assert 21.5 < m.render(0, 128)[0][50, 64] < 22.5


def test_open_rim():
    vs = fixture()
    vs[-1].depth[58:70, 58:70] = -15
    result = (None, None, None, {"multiview": {}})
    assert consider(vs, 128, result) is result
    assert result[-1]["multiview"]["radial"]["reason"] == "Possible open rim"

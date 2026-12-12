import numpy as np
import pytest
import trimesh

from viewsculpt import View
from viewsculpt.fusion.tracks import base_profile, construct_tracks, pair, tips


def test_overhead_depth_resolves_order_and_ignores_offset():
    tips = np.array([[5, 12, 4], [5, 28, 4]], float)
    depth = np.zeros((40, 40))
    depth[12, 28] = depth[28, 12] = 24
    top = View("top", None, np.ones(depth.shape, bool), depth=depth)
    for offset in (0, -300):
        top.depth = depth + offset
        _, ordered = pair(tips, tips, top)
        assert np.array_equal(ordered[:, 1], [28, 12])
    top.mask[12, 28] = False
    _, ordered = pair(tips, tips, top)
    assert np.array_equal(ordered[:, 1], [12, 28])


def test_unmatched_or_disjoint_tips_rejected():
    p = np.array([[6, 10, 4], [8, 20, 5]], float)
    top = View("top", None, np.ones((48, 48), bool), depth=np.zeros((48, 48)))
    with pytest.raises(ValueError):
        pair(p, p[:1], top)
    with pytest.raises(ValueError):
        pair(p, p + np.array([9, 0, 0]), top)


def test_short_islands_ignored():
    m = np.zeros((96, 96), bool)
    m[15:19, 12:18] = True
    m[21:61, 26:36] = True
    m[22:61, 56:66] = True
    m[61:82, 18:80] = True
    assert len(tips(m)) == 2
    assert base_profile(m)[1]


def test_pairing_recovers_two_separate_stems():
    n = 96
    x, y, z = np.ogrid[:n, :n, :n]
    field = ((x - 47.5) / 34) ** 2 + ((y - 74) / 14) ** 2 + ((z - 47.5) / 32) ** 2 <= 1
    for a, b in [(33, 63), (63, 33)]:
        field |= (x - a) ** 2 + (z - b) ** 2 + np.maximum(16 - y, 0) ** 2 + np.maximum(
            y - 72, 0
        ) ** 2 <= 36
    front = field.any(2).T
    side = field.any(0)
    top = field.any(1).T
    views = [
        View(name, None, m, depth=np.zeros_like(m, float))
        for name, m in [
            ("front", front),
            ("left", side),
            ("back", front[:, ::-1]),
            ("right", side[:, ::-1]),
            ("top", top),
        ]
    ]
    views[-1].depth = -np.argmax(field, axis=1).T
    v, f, info = construct_tracks(views, n)
    tm = trimesh.Trimesh(v, f, process=False)
    assert tm.is_volume and tm.euler_number == 2 and tm.body_count == 1
    assert min(info["projection_iou"].values()) > 0.95
    assert info["side"][0][1] > info["side"][1][1]
    views[-1].mask[:] = False
    with pytest.raises(ValueError):
        construct_tracks(views, n)


@pytest.mark.parametrize("motion", [-6, 0, 9])
def test_drift_of_rounded_base(motion):
    from viewsculpt.fusion.tracks import drift

    y, x = np.ogrid[:96, :96]
    h = (y - 65) / 17
    mask = h * h + ((x - 45 - motion * h) / 27) ** 2 < 1
    measured = drift(mask, 65, 17)
    assert np.allclose(measured, [motion, 45, 27], atol=0.6)


def test_drift_rejects_fragment():
    from viewsculpt.fusion.tracks import drift

    mask = np.zeros((96, 96), bool)
    mask[64:68, 20:70] = True
    assert drift(mask, 65, 14) is None


def test_complementary_onsets_need_separate_overhead_peaks():
    from viewsculpt.fusion.tracks import complete_tips

    a = np.array([[8, 60, 6, 0], [26, 22, 6, 0]], float)
    b = np.array([[8, 62, 6, 0], [17, 24, 6, 0]], float)
    d = np.zeros((96, 96))
    v = View("top", None, np.ones_like(d, bool), depth=d)
    with pytest.raises(ValueError):
        complete_tips([a, b], v)
    z, x = np.ogrid[:96, :96]
    for cx, cz in [(60, 62), (57, 24), (22, 29)]:
        d += np.exp(-((x - cx) ** 2 + (z - cz) ** 2) / 80)
    front, side = complete_tips([a, b], v)
    assert np.array_equal(front[:, 1], [60, 57, 22])
    assert np.array_equal(side[:, 1], [62, 24, 29])
    assert np.array_equal(front[:, 0], side[:, 0])
    v.depth[:] = np.nan
    with pytest.raises(ValueError):
        complete_tips([a, b], v)


def test_ambiguous_births_not_completed():
    from viewsculpt.fusion.tracks import complete_tips

    a = np.array([[8, 60, 6, 0], [8, 22, 6, 0]], float)
    with pytest.raises(ValueError, match="simultaneous"):
        complete_tips([a, a], View("top", None, np.ones((96, 96), bool)))

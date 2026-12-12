"""Regression checks for line fitting, including overlapping silhouettes."""

import numpy as np
import pytest

from viewsculpt import axes
from viewsculpt.fusion.multiview import topology


def projected(hole=False):
    n = 96
    x, z = np.ogrid[:n, :n]
    top = np.hypot(x - 48, z - 48) < 38
    if hole:
        top[45:51, 45:51] = False
    data = []
    centers = [(23, 47), (57, 23), (64, 69)]
    for axis in range(2):
        mask = np.zeros((n, n), bool)
        d = np.zeros((2, n, n))
        for i, p in enumerate(centers):
            band = slice(p[axis] - 4, p[axis] + 5)
            mask[10 + i * 4 : 69, band] = True
            d[:, 10 + i * 4 : 69, band] = p[1 - axis]
        mask[65:77, 11:86] = True
        data.append((mask, d))
    return data, top


def test_merged_intervals_keep_three_supports(monkeypatch):
    monkeypatch.setattr(axes, "profiles", lambda _: projected())
    info = {}
    mesh = axes.fit([], info)
    assert topology(mesh.vertices, mesh.faces) == (1, 0)
    assert info["supports"] == 3
    assert info["elliptical"]
    for name, num in [("front", 2), ("left", 3)]:
        depth, _ = mesh.render(name, 96)
        assert len(axes.runs(np.isfinite(depth[55]))) == num


def test_preserve_top_hole(monkeypatch):
    monkeypatch.setattr(axes, "profiles", lambda _: projected(True))
    with pytest.raises(ValueError, match="hole"):
        axes.fit([], {})


def test_slope_with_outlying_pixels():
    row, col = np.ogrid[:128, :128]
    mask = (row > 77 + col * 0.15) & (row <= 92 + col * 0.15) & (col > 10) & (col < 118)
    mask[116, 20:24] = True
    _, slope, _, h = axes.plane(mask)
    assert abs(slope - 0.15) < 0.01
    assert abs(h - 15) < 1
    assert axes.plane(np.zeros_like(mask)) is None

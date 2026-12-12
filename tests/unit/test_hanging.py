"""Check support count, tip shape and silhouette protection independently."""

from types import SimpleNamespace

import numpy as np
from skimage.measure import marching_cubes

from viewsculpt import Mesh
from viewsculpt.geometry.hanging import candidates, trim


def fixture(supports=4, broad=False):
    a = np.zeros((96,) * 3, dtype="f")
    a[8:88, 64:72, 8:88] = 1
    for x, z in [(17, 17), (17, 78), (78, 17), (78, 78)][:supports]:
        a[x - 4 : x + 5, 10:66, z - 4 : z + 5] = 1
    for y in range(36, 66):
        r = 6 if broad else min(5, 1 + (y - 36) // 3)
        a[48 - r : 49 + r, y, 48 - r : 49 + r] = 1
    v, f, *_ = marching_cubes(a, 0.5)
    return Mesh((v.astype(float) - 47.5) / 48, f[:, ::-1].copy())


def test_tip_and_contact_protection():
    assert not list(candidates(fixture(3), 96))
    assert not list(candidates(fixture(broad=True), 96))
    hit, h, seed = next(candidates(fixture(), 96))
    assert h - seed[1] > 20 and hit.sum() > 100


def test_visible_extra_support_survives():
    m = fixture()
    views = [
        SimpleNamespace(name=k, mask=np.isfinite(m.render(k, 96)[0]))
        for k in ["front", "left", "right", "back", "top"]
    ]
    obj, report = trim(m, views)
    assert report["tested"] == 1 and not report["proposals"]
    assert obj is m

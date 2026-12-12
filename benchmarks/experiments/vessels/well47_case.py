"""Flat floors at different heights with an identical vertical wall."""

import sys

import numpy as np
from patch46_case import Mesh, pics, verify, viewsculpt
from patch46_case import cache as old_cache
from patch46_case import dst as previous
from patch46_case import model as old
from patch46_case import tags as controls
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

out = previous.parent.parent / "well47"
dst = out / "release"
fresh = ["high", "low", "solid", "slim"]
tags = [*controls, *fresh]


def cache(t):
    return out / "cache" if t in fresh else old_cache(t)


def baseline(t):
    return (out if t in fresh else previous) / f"{t}.glb"


def model(tag):
    if tag not in fresh:
        return old(tag)
    thin = tag == "slim"
    r, wall, h, a = (38.6, 6.55, 58.3, -26) if thin else (46.2, 10.65, 49.7, 68)
    x, y, z = np.ogrid[-96:97, -96:97, -96:97]
    x = x.astype("f") + 3.37
    z = z.astype("f") - 5.14
    y = y.astype("f")
    rho = np.hypot(x, z)
    u = x * np.cos(np.radians(a)) + z * np.sin(np.radians(a))
    v = z * np.cos(np.radians(a)) - x * np.sin(np.radians(a))
    tube = np.hypot(np.hypot(u - r + 2.3, y - 1.85) - 26.3, v) - 7.24
    d = np.maximum(rho - r, abs(y) - h)
    if tag != "solid":
        bottom = {"high": 26.21, "low": -37.79, "slim": -47.66}[tag]
        d = np.maximum(d, np.minimum(y - bottom, r - wall - rho))
    d = np.minimum(d, np.maximum(tube, r - 2.8 - u))
    d = gaussian_filter(d, 1.22 if thin else 1.04)
    d = np.copysign(np.maximum(abs(d), 0.001), d)
    v, f, *_ = marching_cubes(d, 0, allow_degenerate=False)
    v = v.astype(float) / 96 - 1
    x, y, z = v[f.T]
    if (x * np.cross(y, z)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    from well47_predictions import install

    install()
    assert "/patch46/final/isolate/" in viewsculpt.__file__
    for t in sys.argv[1:]:
        gt = model(t)
        print(t, verify(gt, 0), flush=True)
        res = viewsculpt.reconstruct(
            pics(gt), aligned=True, size=192, fusion="clay", cache=cache(t)
        )
        res.save(out / f"{t}.glb")
        print(t, res.report.get("basin"), flush=True)

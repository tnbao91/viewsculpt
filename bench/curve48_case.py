"""Side grips with changing plane, radius, and an intentionally solid tab."""

import sys

import numpy as np
from patch46_case import (
    Mesh,
    pics,
    verify,
    viewsculpt,
)
from patch46_case import cache as old_cache
from patch46_case import dst as prev
from patch46_case import model as old
from patch46_case import setup as old_setup
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

out = prev.parent.parent / "curve48"
dst = out / "release"
fresh = {
    "twist": (47, 44.6, 0.7, 24.1, 6.75),
    "ripple": (-131, 42.9, -3.6, 26.4, 7.25),
    "lean": (19, 46.2, 2.5, 24.9, 7.45),
    "tab": (47, 44.6, 0.7, 24.1, 6.75),
}
tags = ["wave", "reverse", *fresh]


def setup(t):
    if t not in fresh:
        return old_setup(t)
    a, r, h, b, w = fresh[t]
    return -3.74 / 96, 2.39 / 96, a, r / 96, h / 96, b / 96, w / 96


def cache(t):
    return out / "cache" if t in fresh else old_cache(t)


def baseline(t):
    return (
        prev.parent.parent / "well47/release/wave.glb"
        if t == "wave"
        else out / f"{t}.glb"
    )


def model(t):
    if t not in fresh:
        return old(t)
    a, r, h, b, w = fresh[t]
    x, y, z = np.ogrid[-96:97, -96:97, -96:97]
    x = x.astype("f") + 3.74
    z = z.astype("f") - 2.39
    y = y.astype("f")
    c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    u = x * c + z * s
    v = z * c - x * s
    j = (y - h) / b
    if t == "ripple":
        v = v - 2.8 * np.sin(2.4 * j + 0.6)
        w = w + 0.85 * np.cos(3.9 * j - 0.72)
    elif t == "lean":
        v = v + 2.5 * j
        w = w - 1.23 * j
    else:
        v = v - 3.2 * j + 1.25 * j**3
        w = w + 0.7 * np.sin(3.3 * j)
    k = np.hypot(u - r + 1.73, y - h) - b
    if t == "tab":
        k = np.maximum(k, 0)
    d = np.minimum(
        np.maximum(np.hypot(x, z) - r, abs(y) - 53.32),
        np.maximum(np.hypot(k, v) - w, r - 3 - u),
    )
    d = gaussian_filter(d, 1.12)
    d = np.copysign(np.maximum(abs(d), 0.001), d)
    p, f, *_ = marching_cubes(d, 0, allow_degenerate=False)
    p = p.astype(float) / 96 - 1
    x, y, z = p[f.T]
    if (x * np.cross(y, z)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(p, f)


if __name__ == "__main__":
    from curve48_predictions import install

    install()
    assert "/well47/final/isolate/" in viewsculpt.__file__
    for t in sys.argv[1:]:
        gt = model(t)
        print(t, verify(gt, 2 if t == "tab" else 0), flush=True)
        res = viewsculpt.reconstruct(
            pics(gt), aligned=True, size=192, fusion="clay", cache=cache(t)
        )
        res.save(out / f"{t}.glb")
        print(
            t,
            len(res.mesh.vertices) * 2 - len(res.mesh.faces),
            res.report.get("reattach"),
            flush=True,
        )

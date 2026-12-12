"""Unseen curved handles on hollow and solid vessels."""

import sys

import numpy as np
from join45_case import Mesh, pics, verify, viewsculpt
from join45_case import cache as previous_cache
from join45_case import model as old
from join45_case import out as prev
from join45_case import setup as previous_setup
from join45_case import tags as previous_tags
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

out = prev.parent / "patch46"
dst = out / "release"
fresh = {
    "mug": (34, 0.421, 0.021, 0.275, 0.082),
    "reverse": (158, 0.452, -0.053, 0.241, 0.074),
    "wave": (-44, 0.49, 0.032, 0.263, 0.069),
}
tags = [*previous_tags, *fresh]


def setup(tag):
    if tag not in fresh:
        return previous_setup(tag)
    a, r, h, b, w = fresh[tag]
    return 0.022, -0.042, a, r, h, b, w


def model(tag):
    if tag not in fresh:
        return old(tag)
    cx, cz, angle, r, h, b, w = setup(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] - cx, t[None, :, None], t[None, None, :] - cz
    u = x * np.cos(np.deg2rad(angle)) + z * np.sin(np.deg2rad(angle))
    v = z * np.cos(np.deg2rad(angle)) - x * np.sin(np.deg2rad(angle))
    rho = np.hypot(x, z)
    d = np.maximum(rho - r, abs(y) - 0.541)
    if tag == "mug":
        d = np.maximum(d, np.minimum(y + 0.409, r - 0.083 - rho))
        w = w * (1 + 0.26 * np.exp(-(((u - r) / 0.08) ** 2)))
    if tag == "reverse":
        w = w * (1 - 0.64 * (y - h))
    if tag == "wave":
        w = w * (1 + 0.13 * np.cos(17 * (y - h)))
        v = v + 0.027 * np.sin(7 * y)
    k = np.hypot(u - r + 0.026, y - h) - b
    tube = np.hypot(k, v) - w
    d = np.minimum(d, np.maximum(tube, r - 0.028 - u))
    if tag == "wave":
        d = gaussian_filter(d, 1.06)
        d = np.copysign(np.maximum(abs(d), 0.00001), d)

    verts, f, *_ = marching_cubes(
        d if tag == "wave" else gaussian_filter(d, 1.06), 0, allow_degenerate=False
    )
    verts = verts.astype(float) / 96 - 1
    a, b, c = verts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(verts, f)


def cache(tag):
    return out / "cache" if tag in fresh else previous_cache(tag)


def baseline(tag):
    return out / f"{tag}.glb" if tag in fresh else prev / f"release/{tag}.glb"


if __name__ == "__main__":
    from patch46_predictions import install

    install()
    assert "/join45/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        gt = model(tag)
        print(tag, verify(gt, None), flush=True)
        res = viewsculpt.reconstruct(
            pics(gt), aligned=True, size=192, fusion="clay", cache=cache(tag)
        )
        res.save(out / f"{tag}.glb")
        print(tag, res.report.get("junction"), flush=True)

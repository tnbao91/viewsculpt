"""Test open handles on a hollow asymmetric vessel."""

import sys

import numpy as np
from arch_fixture import pics
from body_build import verify
from hidden_score import Mesh, distances, probes, root
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt

out = root.parent / "handle"


def model(tag):
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] + 0.163, t[None, :, None], t[None, None, :] - 0.043
    r = np.hypot(x, z)
    if tag == "jug":
        d = np.maximum(r - 0.504, abs(y) - 0.438)
        floor = -0.261 + 0.699 * (r / 0.412) ** 2.15
        d = np.maximum(d, (y - floor) * 0.38)
        u, w = abs(x - 0.613) - 0.137, abs(y - 0.018) - 0.151
        rect = (
            np.hypot(np.maximum(u, 0), np.maximum(w, 0))
            + np.minimum(0, np.maximum(u, w))
            - 0.071
        )
        h = np.hypot(rect, z) - 0.071
        d = np.minimum(d, np.maximum(h, 0.478 - x))
    else:
        d = np.maximum(r - 0.453, abs(y) - 0.473)
        floor = np.maximum(-0.354, 0.473 + 3.4 * (r - 0.389))
        d = np.maximum(d, (y - floor) * 0.32)
        angle = {"cup": 0, "turn": 32, "back": -54}[tag] * np.pi / 180
        u, v = (
            x * np.cos(angle) + z * np.sin(angle),
            z * np.cos(angle) - x * np.sin(angle),
        )
        h = np.hypot(np.hypot(u - 0.441, y - 0.045) - 0.291, v) - 0.076
        d = np.minimum(d, np.maximum(h, 0.421 - u))
    d = gaussian_filter(d, 1.13)
    verts, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    verts = verts.astype(float) / 96 - 1
    a, b, c = verts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(verts, f)


if __name__ == "__main__":
    assert "/robust/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        obj = model(tag)
        print(tag, verify(obj, None), flush=True)
        result = viewsculpt.reconstruct(
            pics(obj), size=192, aligned=True, fusion="clay", cache=out / tag
        )
        result.save(out / f"{tag}.glb")
        b = Mesh.load(out / f"{tag}.glb")
        p, s = probes(obj, 8393, 80000)
        d = distances(b, p)
        print(
            tag,
            verify(b, None),
            result.report.get("basin"),
            (~s).sum(),
            d[~s].mean(),
            d[s].mean(),
            flush=True,
        )

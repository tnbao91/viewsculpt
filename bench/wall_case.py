"""Test open handles on a hollow asymmetric vessel."""

import sys

import numpy as np
from arch_fixture import pics
from body_build import verify
from grip_case import model as old
from hidden_score import Mesh, distances, probes, root
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt

out = root.parent / "wall"


def model(tag):
    if tag not in ("groove", "ridge", "short"):
        return old(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] - 0.119, t[None, :, None], t[None, None, :] + 0.061
    a = np.deg2rad(121 if tag == "short" else 153)
    u, v = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)
    d = np.maximum(np.hypot(x, z) - 0.402, abs(y) - 0.532)
    # Local relief changes only the wall, not the handle or its feet.
    sign = 1 if tag == "groove" else -1
    d += (
        sign
        * 0.046
        * np.exp(
            -(((u - 0.401) / 0.18) ** 2) - (v / 0.062) ** 2 - ((y + 0.023) / 0.114) ** 4
        )
    )
    q, w = abs(u - 0.472) - 0.112, abs(y + 0.027) - 0.157
    curve = (
        np.hypot(np.maximum(q, 0), np.maximum(w, 0))
        + np.minimum(0, np.maximum(q, w))
        - 0.124
    )
    d = np.minimum(d, np.maximum(np.hypot(curve, v) - 0.082, 0.367 - u))
    if tag == "short":
        d = np.maximum(np.hypot(x, z) - 0.441, abs(y) - 0.382)
        h = np.hypot(np.hypot(u - 0.438, y) - 0.23, v) - 0.059
        d = np.minimum(d, np.maximum(h, 0.41 - u))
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
    assert "/grip/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        obj = model(tag)
        print(tag, verify(obj, None), flush=True)
        result = viewsculpt.reconstruct(
            pics(obj),
            size=192,
            aligned=True,
            fusion="clay",
            cache=out.parent / "grip/case",
        )
        result.save(out / f"{tag}.glb")
        b = Mesh.load(out / f"{tag}.glb")
        p, s = probes(obj, 8393, 80000)
        d = distances(b, p)
        print(
            tag,
            verify(b, None),
            result.report.get("grip"),
            (~s).sum(),
            d[~s].mean(),
            d[s].mean(),
            flush=True,
        )

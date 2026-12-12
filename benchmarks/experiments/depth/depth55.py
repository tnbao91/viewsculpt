"""Test identical projections with different hidden clearance, keeping cap height fixed."""

import runpy
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rib54_run import names
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt
from viewsculpt.mesh import Mesh, render, rotation

root = Path("audit/depth55")
# height, half-width, x, bottom radius, cap radius, blur, lighting
cases = {
    "pebble": (5, 6, -9, 3, 3, 0, [-0.59, 0.49, 0.64]),
    "stile": (8, 5, 0, 4, 3, 0, [-0.59, 0.49, 0.64]),
    "vault": (10, 7, 12, 4, 4, 0, [-0.59, 0.49, 0.64]),
    "mist": (7, 6, 4, 3, 3, 0.6, [-0.59, 0.49, 0.64]),
    "sun": (6, 5, -6, 3, 3, 0, [0.58, 0.4, 0.71]),
    "wide": (9, 9, 10, 5, 4, 0.35, [-0.35, 0.69, 0.63]),
}


def images(t):
    return {k: root / t / f"{k}.png" for k in names}


def build(t, gap):
    h, w, dx, r, s, blur, light = cases[t]
    x, y, z = np.ogrid[-80:81, -70:71, -32:33]

    def sdf(x, y, z, r):
        return (
            np.sqrt(
                np.maximum(x + r, 0) ** 2
                + np.maximum(y + r, 0) ** 2
                + np.maximum(z + r, 0) ** 2
            )
            - r
        )

    floor = 21 - h - gap
    u = sdf(abs(x) - 72, abs(y) - 59, abs(z) - 21, 8)
    u = np.maximum(u, -sdf(abs(x + 1) - 49, abs(y - 2) - 40, floor - z, r))
    u = np.minimum(u, sdf(abs(x - dx) - w, abs(y - 2) - 28, abs(z - floor) - h, s))
    v, f, *_ = marching_cubes(-gaussian_filter(u, 0.7), 0, allow_degenerate=False)
    v = (v - [80, 70, 32]) / 96
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    m = Mesh(v, f)
    path = root / t
    path.mkdir(exist_ok=True)
    m.save(path / f"gap{gap}.glb")
    for k, p in images(t).items():
        depth, n = render(m.vertices * 96, m.faces, rotation(k), 192)
        g = 71 + 118 * np.maximum(0, n @ light) + 21 * n[:, :, 2]
        rgba = np.dstack(
            [
                gaussian_filter(g, blur)[:, :, None] * [0.97, 1.02, 1],
                np.isfinite(depth) * 255,
            ]
        ).astype("uint8")
        if gap == 2:
            Image.fromarray(rgba).save(p)
        else:
            diff = abs(rgba.astype(int) - np.asarray(Image.open(p)))
            print(t, k, (diff.max(2) > 0).sum(), diff.max(), flush=True)
            if diff.max():
                Image.fromarray(rgba).save(path / f"far-{k}.png")


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "build":
        for t in cases:
            for gap in (2, 10):
                build(t, gap)
    elif mode == "cache":
        import edge49_case

        edge49_case.images = images
        sys.argv.extend(cases)
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        import edge49_batch

        edge49_batch.install()
        for t in sys.argv[1:]:
            print(t, flush=True)
            result = viewsculpt.reconstruct(
                images(t), size=192, aligned=True, fusion="clay"
            )
            result.save(root / t / "base.glb")
            print(result.report.get("partition"), flush=True)

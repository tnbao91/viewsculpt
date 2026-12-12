"""Rounded solid with a tilted, recessed plane for independent profile tests."""

from pathlib import Path

import numpy as np
from fixtures import photo
from model_audit import names
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh

root = Path(__file__).resolve().parents[1] / "audit/rim50"


def solid(angle, depth, r, shift=0, blur=0.8):
    a = np.deg2rad(angle)
    x, y, z = np.ogrid[-86:87, -86:87, -86:87]
    u = y * np.cos(a) + z * np.sin(a)
    w = z * np.cos(a) - y * np.sin(a)

    def box(x, y, z, r):
        return (
            np.sqrt(
                np.maximum(x + r, 0) ** 2
                + np.maximum(y + r, 0) ** 2
                + np.maximum(z + r, 0) ** 2
            )
            - r
        )

    f = box(abs(x) - 67, abs(u) - 61, abs(w) - 24, 7)
    if depth:
        hole = box(abs(x - 4) - 45, abs(u - shift) - 35, 24 - depth - w, r)
        f = np.maximum(f, -hole)
    v, f, *_ = marching_cubes(gaussian_filter(-f, blur), 0, allow_degenerate=False)
    v = (v - 86) / 96
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    for i, (angle, d, r) in enumerate(
        [
            (12, 8, 3),
            (12, 15, 5),
            (17, 12, 4),
            (24, 10, 5),
            (24, 17, 3),
            (30, 20, 6),
            (18, 4, 3),
            (22, 0, 0),
            (0, 13, 4),
            (16, 19, 4),
            (27, 14, 3),
            (20, 9, 4),
        ]
    ):
        path = root / f"p{i}"
        path.mkdir(exist_ok=True)
        m = solid(angle, d, r, shift=i % 5 - 2.3, blur=0.65 + 0.12 * (i % 3))
        m.save(path / "truth.glb")
        for k in names:
            photo(*m.render(k, 192)).save(path / f"{k}.png")
        print(path.name, angle, d, r, flush=True)

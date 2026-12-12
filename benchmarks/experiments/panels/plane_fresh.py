"""Independent hard-surface targets with cutouts, bevels and a sloped front."""

import sys

import numpy as np
from fixtures import photo
from plane_probe import dest, names
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def make(tag):
    t = np.arange(-96, 97, dtype=np.float32)
    x, y, z = t[:, None, None], t[None, :, None], t[None, None, :]
    field = np.full((193, 193, 193), 100, dtype=np.float32)

    def box(c, s, r=3, cut=False, pitch=0):
        a = np.deg2rad(pitch)
        u = x - c[0]
        v = (y - c[1]) * np.cos(a) + (z - c[2]) * np.sin(a)
        w = (z - c[2]) * np.cos(a) - (y - c[1]) * np.sin(a)
        d, e, f = [np.abs(q) - h + r for q, h in zip((u, v, w), s)]
        sdf = (
            np.sqrt(
                np.maximum(0, d) ** 2 + np.maximum(0, e) ** 2 + np.maximum(0, f) ** 2
            )
            - r
        )
        if cut:
            np.maximum(field, -sdf, out=field)
        else:
            np.minimum(field, sdf, out=field)

    if tag == "pad":
        box([0, -5, 0], [70, 62, 26], 9)
        box([-10, 5, 27], [41, 41, 10], 5, True)
        for x0 in (-32, 12):
            for y0 in (-15, 25):
                box([x0, y0, 17], [10, 10, 6], 4)
        box([51, -10, 26], [6, 27, 5], 3)
    elif tag in ("switches", "thin"):
        box([2, -3, 0], [60, 71, 24], 9)
        depth = 8 if tag == "switches" else 4
        box([11, 10, 34 - depth], [29, 46, 10], 5, True)
        for j in (-1, 1):
            box([11, 10 + j * 22, 24 - depth], [16, 7, 5], 4)
        box([-37, -48, 23], [12, 10, 5], 4)
    elif tag in ("keys", "mixed", "surface"):
        box([0, 0, 0], [74, 52, 25], 8)
        if tag != "surface":
            box([-9, 8, 26], [49, 27, 10], 5, True)
        for i, dx in enumerate((-30, 0, 30)):
            w = 6 if tag != "mixed" else 5 + i * 2
            h = 12 if tag != "mixed" else 15 - 4 * i
            box([dx - 9, 8, 16 if tag != "surface" else 25], [w, h, 6], 3)
        box([49, -32, 25], [10, 7, 5], 3)
    elif tag == "radio":
        box([0, -14, 0], [71, 45, 26], 9)
        box([0, 43, 0], [57, 26, 9], 6)
        box([0, 44, 0], [45, 14, 20], 5, True)
        box([27, 2, 27], [28, 14, 8], 4, True)
        for i in range(4):
            box([7 + 13 * i, -32, 28], [5, 6, 6], 2)
        for i in range(5):
            box([-51 + 10 * i, -13, 26], [3, 27, 4], 2)
        for sign in (-1, 1):
            box([sign * 43, -61, 0], [14, 6, 17], 3)
    elif tag == "console":
        box([0, -43, -3], [72, 17, 51], 5)
        box([0, 6, -8], [60, 53, 19], 7, pitch=16)
        box([0, 15, 11], [49, 34, 10], 4, True, 16)
        for j in (-1, 1):
            box([j * 41, -26, 32], [14, 7, 9], 4)
        box([0, 61, -17], [17, 10, 11], 3)
    elif tag in ("raised", "shallow", "deep"):
        box([-5, 2, 0], [76, 50, 22], 7)
        depth = {"raised": 6, "shallow": 4, "deep": 12}[tag]
        box([-17, 5, 22 + 10 - depth], [39, 26, 10], 5, tag != "raised")
        for y0 in (-16, 14):
            box([44, y0, 22], [8, 9, 6], 4)
        box([-27, 53, 0], [15, 6, 11])
    else:
        raise ValueError(tag)
    v, f, *_ = marching_cubes(gaussian_filter(-field, 0.68), 0, allow_degenerate=False)
    v = v / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    from clay_five import run

    folder = dest / sys.argv[1]
    folder.mkdir()
    gt = make(sys.argv[1])
    gt.save(folder / "target.glb")
    for k in names:
        photo(*gt.render(k, 192)).save(folder / (k + ".png"))
    run(folder, folder / "base", cpu=True, warp=True, planes=True)

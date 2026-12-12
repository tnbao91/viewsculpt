"""Single fresh hard-surface toy. Rounded boxes with a raised hand and a recessed visor."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from transfer_shapes import dest, names, photo

from viewsculpt import Mesh


def make():
    t = np.linspace(-96, 96, 193, dtype="f")
    x, y, z = t[:, None, None], t[None, :, None], t[None, None, :]
    field = np.full((193, 193, 193), 100, dtype="f")

    def box(center, size, r, angle=0, cut=False):
        a, b, c = center
        ca, sa = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        px = (x - a) * ca + (y - b) * sa
        py = (y - b) * ca - (x - a) * sa
        u, v, w = [np.abs(d) - s + r for d, s in zip((px, py, z - c), size)]
        q = (
            np.sqrt(
                np.maximum(0, u) ** 2 + np.maximum(0, v) ** 2 + np.maximum(0, w) ** 2
            )
            - r
        )
        if cut:
            np.maximum(field, -q, out=field)
        else:
            np.minimum(field, q, out=field)

    box([0, 40, 0], [43, 28, 28], 10)
    box([0, 41, 29], [35, 18, 9], 7, cut=True)
    box([0, 11, 0], [19, 10, 18], 4)
    box([0, -18, 0], [35, 29, 24], 8)
    box([0, -13, 24], [14, 10, 4], 3)
    box([15, 74, 0], [3, 10, 3], 2)
    box([15, 84, 0], [7, 7, 7], 6)
    for s in (-1, 1):
        box([s * 16, 41, 21], [5, 10, 4], 4)
        box([s * 44, 39, -3], [6, 13, 11], 4)
        box([s * 18, -54, -1], [11, 15, 12], 4)
        box([s * 18, -72, 6], [16, 11, 21], 5)
    box([-46, -14, 0], [12, 21, 13], 8, -18)
    box([-55, -39, 3], [13, 14, 15], 7, -10)
    box([47, 0, 0], [20, 10, 12], 7, 18)
    box([66, 13, 3], [10, 20, 12], 6, 12)
    box([62, 36, 6], [12, 13, 14], 7, 12)
    v, f, *_ = marching_cubes(gaussian_filter(-field, 0.62), 0, allow_degenerate=False)
    v = v / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    from transfer_build import build

    folder = dest / "robot"
    folder.mkdir(exist_ok=True)
    gt = make()
    gt.save(folder / "truth.glb")
    for k in names:
        photo(*gt.render(k, 192)).save(folder / (k + ".png"))
    build("robot")

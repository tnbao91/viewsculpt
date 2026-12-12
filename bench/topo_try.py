import sys

import numpy as np
import trimesh
from scipy import ndimage as nd
from topo_local import nearby
from topo_probe import euler, field, inputs, marching_cubes

from viewsculpt.volume import lifted


def stats(a):
    v, f, *_ = marching_cubes(a, 0, allow_degenerate=False)
    t = trimesh.Trimesh(v, f, process=False)
    return len(v) - len(f) // 2, t.body_count, t.is_watertight


def run(tag):
    a = field(tag)
    b = nd.gaussian_filter(a, 0.5)
    i = nearby(a)
    mask = np.zeros_like(a, bool)
    mask[tuple(i.T)] = True
    mask = nd.binary_dilation(mask, iterations=3)
    for v in inputs(tag):
        holes = nd.binary_fill_holes(v.mask) & ~v.mask
        mask &= ~lifted(nd.binary_dilation(holes, iterations=2), v.R)
    labels, n = nd.label(mask)
    print(tag, stats(a), stats(b), n, len(i), flush=True)
    for j, box in enumerate(nd.find_objects(labels), 1):
        lo = np.array([s.start for s in box])
        hi = np.array([s.stop for s in box])
        if np.any(lo < 2) or np.any(hi > 190):
            continue
        crop = tuple(slice(x - 2, y + 2) for x, y in zip(lo, hi))
        patch = labels[crop] == j
        x = a[crop]
        y = np.where(patch, b[crop], x)
        if min(y.max(), x.max()) <= 0 or max(y.min(), x.min()) >= 0:
            continue
        if (d := euler(y) - euler(x)) != 0:
            z = a.copy()
            z[crop] = y
            print(
                lo,
                hi,
                d,
                stats(z),
                patch.sum(),
                np.sum((x > 0) != (y > 0)),
                [stats(z + k) for k in [-0.1, 0.1]],
                flush=True,
            )


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)

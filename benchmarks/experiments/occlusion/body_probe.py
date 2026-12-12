"""Horizontal cross-sections sampled via sorted front-to-back triangle hits."""

import numpy as np
from model_audit import OUT, ROOT, names
from numba import njit

from viewsculpt import Mesh, prepare

dest = ROOT / "audit/body"
dest.mkdir(exist_ok=True)


def inputs():
    src = Mesh.load(ROOT / "audit/lines/verified/reduced.glb")
    views = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 192, aligned=True)
    return src, views


@njit(cache=True)
def voxel(v, f, n, lo, hi):
    a = np.zeros((hi - lo, n, n), np.int16)
    for i, j, k in f:
        x, y, z = v[i]
        ux, uy, uz = v[j] - v[i]
        vx, vy, vz = v[k] - v[i]
        det = ux * vy - uy * vx
        if abs(det) < 1e-10:
            continue
        for r in range(
            max(lo, int(np.ceil(y + min(0.0, uy, vy)))),
            min(hi, int(np.floor(y + max(0.0, uy, vy))) + 1),
        ):
            for c in range(
                max(0, int(np.ceil(x + min(0.0, ux, vx)))),
                min(n, int(np.floor(x + max(0.0, ux, vx))) + 1),
            ):
                s = ((c - x) * vy - (r - y) * vx) / det
                t = ((r - y) * ux - (c - x) * uy) / det
                if s >= 0 and t >= 0 and s + t <= 1:
                    d = int(np.ceil(z + uz * s + vz * t))
                    if d < n:
                        a[r - lo, c, max(0, d)] += 1 if det > 0 else -1
    return a


def grid(m, n, lo, hi):
    v = m.vertices * (n / 2) * [1, -1, 1] + (n - 1) / 2 + [0.000041, 0.000023, 0]
    a = voxel(v, m.faces, n, lo, hi)
    return np.cumsum(a, axis=2, dtype=np.int16) != 0


if __name__ == "__main__":
    src, _ = inputs()
    gt = Mesh.load(OUT / "otter/truth.glb")
    t, m = [grid(obj, 192, 98, 175) for obj in (gt, src)]
    for y in [120, 141, 150, 160]:
        print(y)
        q = t[y - 98].astype(int) * 2 + m[y - 98]
        for row in q[35:159:3, 31:149:5].T[::-1]:
            print("".join(" +x#"[i] for i in row))

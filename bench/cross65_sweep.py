"""Counterfactual horizontal ellipse sweep on two materials, with identical cameras."""

import cross65_sweep_panel as panel
import general57_score as score
import light64_materials as mat
import numpy as np
from cross65_cases import root
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt import Mesh, prepare
from viewsculpt.contour import project
from viewsculpt.legtrace import profiles
from viewsculpt.surface import guard


def sweep(vs):
    n = len(vs[0].mask)
    for v in vs:
        v.depth = np.zeros_like(v.mask, float)
    data, top = profiles(vs)
    x, z = np.ogrid[:n, :n]
    field = np.full((n, n, n), -3.0, np.float32)
    for j in range(n):
        ids = [np.flatnonzero(m[j]) for m, _ in data]
        if min(map(len, ids)) == 0:
            continue
        (cx, rx), (cz, rz) = [((a[0] + a[-1]) / 2, (a[-1] - a[0] + 1) / 2) for a in ids]
        val = (1 - np.hypot((x - cx) / rx, (z - cz) / rz)) * min(rx, rz)
        field[:, j, :] = np.clip(np.where(top, val, -3), -3, 3)
    field = nd.gaussian_filter(field, 0.94)
    field = np.copysign(np.maximum(abs(field), 0.003), field)
    v, f, *_ = marching_cubes(field, 0, allow_degenerate=False)
    m = Mesh((v - (n - 1) / 2) * 2 / n, f[:, ::-1].copy())
    m = project(m, vs, steps=6, passes=6)
    guard(m.vertices, m.vertices, m.faces)
    return m


if __name__ == "__main__":
    score.root = root / "finish"
    panel.root = score.root
    for t in mat.tags:
        vs = prepare(mat.images(t), 192, aligned=True)
        m = sweep(vs)
        m.save(score.root / t / "sweep.glb")
        score.audit(t, "sweep")
    panel.show([(t, 37) for t in mat.tags], "../release/sweep.png", "sweep", 204)

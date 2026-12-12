"""Selective pre-smoothing before fitting thin relief. Protect detected analytic parts."""

import numpy as np
from lod_repair import fix
from part_fit import shape
from scipy.sparse import coo_matrix

from viewsculpt import Mesh


def smooth(obj, parts, size, steps):
    v = obj.vertices * size / 2
    f = obj.faces
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    deg = A.sum(1).A1[:, None]
    weight = np.ones(len(v))
    for p in parts:
        center, Q = shape(p[:7], p[7], size)
        d = v - center
        delta = np.sqrt(((d @ np.linalg.inv(Q)) * d).sum(1))
        weight = np.minimum(weight, np.clip((delta - 1.06) * 4, 0, 1))
    for _ in range(steps):
        for alpha in [0.52, -0.32]:
            v += alpha * weight[:, None] * ((A @ v) / deg - v)
    return fix(Mesh(v * 2 / size, f))[0]

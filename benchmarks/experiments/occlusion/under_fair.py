"""Locally fair a visible underside while keeping the upper mesh fixed."""

import numpy as np
from body_mirror import ramp
from lod_repair import fix
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve
from under_profile import target

from viewsculpt import Mesh
from viewsculpt.mesh import normals


def support(m):
    v = m.vertices * 96
    d, z = v[:, 1], v[:, 2]
    depth = m.render("bottom", 576)[0] / 3
    # With bottom camera image x is world X, image row is negative Z.
    hit = map_coordinates(
        np.where(np.isfinite(depth), depth, -192),
        [287.5 - z * 3, 287.5 + v[:, 0] * 3],
        order=1,
        mode="nearest",
    )
    return ramp((1.4 - np.abs(hit + d)) / 1.15)


def solve(
    m, profile, weight=1.0, strength=1.0, extent=0.34, regularize=1.0, local=True
):
    v = m.vertices * 96
    f = m.faces
    y = -v[:, 1]
    down = -normals(v, f)[:, 1]
    visible = support(m)
    goal, cos = target(v, profile)
    floor = profile["floor"]
    h = profile["height"]
    proximity = ramp((y - floor + max(12, h + 4)) / 6)
    mask = visible * proximity * ramp((down + 0.12) / 0.55)
    if local:
        mask *= ramp((cos + 0.01) / 0.24)
    keep = mask > 0.001
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    deg = adj.sum(1).A1
    lap = eye(len(v), format="csr") - diags(1 / np.maximum(deg, 1)) @ adj
    delta = goal - y
    confidence = ramp((cos - extent) / 0.34) * ramp((7 - abs(delta)) / 3)
    constraint = confidence * weight
    n = keep.sum()
    if n < 10:
        raise ValueError("No support region")
    tether = 0.07 + 1.6 * (1 - mask) ** 2
    K = lap[:, keep]
    # Minimize roughness of final heights and the variation of displacement.
    a = strength * (K.T @ K)
    reg = regularize * lap[keep][:, keep]
    mat = a + reg + diags((tether + constraint)[keep])
    rhs = (constraint * delta)[keep] - strength * (K.T @ (lap @ y))
    shift = np.zeros(len(v))
    shift[keep] = spsolve(mat.tocsc(), rhs)
    shift *= mask
    dv = np.zeros_like(v)
    dv[:, 1] = -shift

    def cross(t):
        a, b, c = t[f.T]
        return np.cross(b - a, c - a)

    ref = cross(v)
    for _ in range(18):
        bad = (cross(v + dv) * ref).sum(1) < 0.12 * (ref**2).sum(1)
        if not bad.any():
            break
        dv[np.unique(f[bad])] *= 0.6
    else:
        raise ValueError("triangle flips")
    return fix(Mesh((v + dv) / 96, f))[0]

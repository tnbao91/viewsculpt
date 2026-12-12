"""Bilateral normal guidance with a sparse solve for vertex displacements."""

import numpy as np
from body_mirror import ramp
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from viewsculpt import Mesh
from viewsculpt.images import unit


def system(mesh):
    v = mesh.vertices * 96
    f = mesh.faces
    a, b, c = v[f.T]
    area = np.cross(b - a, c - a)
    n = unit(area)
    size = np.linalg.norm(area, axis=1)
    face = np.arange(len(f))
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    edges = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    degree = np.maximum(1, edges.sum(1).A1)
    lap = diags(1 / degree) @ (diags(degree) - edges)
    V = coo_matrix(
        (np.ones(len(i)), (i, np.repeat(face, 3))), shape=(len(v), len(f))
    ).tocsr()
    return v, f, n, size, lap, V


def filtered(n, size, V, angle, steps):
    adj = (V.T @ V).tocoo()
    i, j = adj.row, adj.col
    weight = size[j] * np.exp(-np.sum((n[i] - n[j]) ** 2, axis=1) / (2 * angle**2))
    W = coo_matrix((weight, (i, j)), shape=adj.shape).tocsr()
    target = n
    for _ in range(steps):
        target = unit(W @ target)
    return target


def deform(mesh, angle=0.28, steps=5, tether=0.08, support=None, bias=0.0, lock=None):
    v, f, n, size, L, V = system(mesh)
    target = filtered(n, size, V, angle, steps)
    normal = unit(V @ (n * size[:, None]))
    if support is not None:
        c, r = support[:3], support[3:]
        u = (v[f].mean(1) - c) / r
        smooth = unit(u / r)
        reliability = ramp((0.78 - np.linalg.norm(n - smooth, axis=1)) / 0.52) * ramp(
            (0.16 - abs(np.linalg.norm(u, axis=1) - 1)) / 0.10
        )
        target = unit(target + (smooth - target) * reliability[:, None] * bias)
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    guide = np.repeat(target, 3, axis=0)
    length = np.maximum(0.35, np.linalg.norm(v[i] - v[j], axis=1))
    w = np.sqrt(np.repeat(np.minimum(size, 4), 3)) / length
    rows = np.arange(len(i))
    B = coo_matrix(
        (
            np.r_[np.sum(normal[i] * guide, 1) * w, -np.sum(normal[j] * guide, 1) * w],
            (np.r_[rows, rows], np.r_[i, j]),
        ),
        shape=(len(i), len(v)),
    ).tocsr()
    y = np.sum((v[j] - v[i]) * guide, 1) * w
    hold = np.full(len(v), tether)
    if support is not None:
        hold += 1e4 * ramp((abs(np.linalg.norm((v - c) / r, axis=1) - 1) - 0.08) / 0.08)
    if lock is not None:
        hold += lock
    delta = spsolve((B.T @ B + 0.4 * (L.T @ L) + diags(hold)).tocsc(), B.T @ y)
    dv = normal * delta[:, None]

    def cross(points):
        a, b, c = points[f.T]
        return np.cross(b - a, c - a)

    ref = cross(v)
    for step in range(24):
        trial = v + dv
        bad = (cross(trial) * ref).sum(1) < 0.35 * np.sum(ref * ref, 1)
        if not bad.any():
            return Mesh(trial / 96, f)
        dv[np.unique(f[bad])] *= 0.5 if step < 4 else 0
    raise ValueError("flipped faces")

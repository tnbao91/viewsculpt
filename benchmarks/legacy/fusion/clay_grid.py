"""Multiscale free-form deformation of a fixed mesh under five-view shading."""

import numpy as np
from scipy.sparse import coo_matrix

from ..mesh import Mesh
from .clay_math import distance, grad


def basis(v, h):
    pos = v / h
    center = np.floor(pos + 0.5).astype(int)
    u = pos - center
    weights = np.stack([0.5 * (0.5 - u) ** 2, 0.75 - u**2, 0.5 * (0.5 + u) ** 2], 1)
    offset = np.indices((3, 3, 3)).reshape(3, -1).T
    i = center - center.min(0)
    shape = i.max(0) + 3
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    ids = (i @ stride)[:, None] + (offset @ stride)[None]
    _, cols = np.unique(ids.ravel(), return_inverse=True)
    w = (
        weights[:, offset[:, 0], 0]
        * weights[:, offset[:, 1], 1]
        * weights[:, offset[:, 2], 2]
    )
    return coo_matrix((w.ravel(), (np.repeat(np.arange(len(v)), 27), cols))).tocsr()


def deform(
    mesh,
    views,
    data,
    levels=(6, 3, 1.5),
    steps=15,
    rate=0.16,
    edge=140,
    regular=0.0,
    fixed=None,
    tv=0,
    constraint=None,
):
    contours = None
    if edge:
        contours = edge, [distance(a.mask) for a in views]
    f = mesh.faces
    n = len(views[0].mask)
    v = mesh.vertices * (n / 2)
    normal_prior = variation(v, f, tv) if tv else None
    if constraint is not None:
        tv_prior = normal_prior

        def combined(n):
            value, gradient = constraint(n)
            if tv_prior is None:
                return value, gradient
            e, g = tv_prior(n)
            return value + e, gradient + g

        normal_prior = combined
    for h in levels:
        B = basis(v, h * n / 192)
        mass = B.sum(0).A1[:, None]
        lock = (
            1
            if fixed is None
            else np.exp(
                -8 * (B.T @ fixed.astype(float))[:, None] / np.maximum(mass, 0.1)
            )
        )
        start = v.copy()
        c = 0
        mom = scale = 0
        best = np.inf
        selected = start
        for i in range(steps + 1):
            loss, g, _ = grad(
                v, f, data, grazing=True, contours=contours, normal_prior=normal_prior
            )
            if loss < best:
                best = loss
                selected = v
            if i == steps:
                break
            if regular:
                import igl

                g -= regular * (igl.cotmatrix(v, f) @ v)
            d = B.T @ g / np.maximum(mass, 0.4)
            mom = 0.75 * mom + 0.25 * d
            scale = 0.9 * scale + 0.1 * (d * d).sum(1, keepdims=True)
            c = 0.99 * c - lock * rate * (1 - 0.9 * i / steps) * mom / np.sqrt(
                scale + 25
            )
            v = start + B @ c
        v = selected
        yield Mesh(v * (2 / n), f)


def variation(v, f, strength):
    # Frozen edge area and length, smooth L1 on normal differences.
    a, b, c = v[f.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    mask = i < j
    i, j = i[mask], j[mask]
    length = np.maximum(0.3, np.linalg.norm(v[i] - v[j], axis=1))
    w = strength * np.minimum(5, area.repeat(3)[mask]) / (length * 3)
    k = np.arange(len(i))
    D = coo_matrix(
        (np.r_[np.ones(len(i)), -np.ones(len(i))], (np.r_[k, k], np.r_[i, j])),
        shape=(len(i), len(v)),
    ).tocsr()

    def prior(n):
        d = D @ n
        size = np.sqrt(np.sum(d * d, 1) + (0.035 * length) ** 2)
        return np.sum(w * size), D.T @ (d * (w / size)[:, None])

    return prior

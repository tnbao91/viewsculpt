"""Sample a smooth volumetric displacement from an analytic support and locked features."""

import numpy as np
from body_mirror import ramp
from curve_build import paths
from part_fit import shape
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from viewsculpt import Mesh


def field(m, head, supports, parts, rows, sigma=2.0, extent=6, front=False):
    v = m.vertices * 96

    def sphere(p):
        rel = (v - p[:3]) / p[3:]
        radius = np.maximum(np.linalg.norm(rel, axis=1), 0.01)
        normal = rel / p[3:]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 0.001)
        return (radius - 1) * np.mean(p[3:]), normal

    d, n = sphere(head)
    w = ramp((extent - abs(d)) / 3) * ramp(
        ((v[:, 1] - head[1]) / head[4] + 0.95) / 0.22
    )
    if front:
        w *= ramp(((v[:, 2] - head[2]) / head[5] - 0.05) / 0.32)
    for p in supports:
        a, b = sphere(p)
        w = np.maximum(w, ramp((extent - abs(a)) / 3) * ramp((d + 1) / 3))
        take = a < d
        n[take] = b[take]
        d = np.minimum(d, a)
    for q in parts:
        c, Q = shape(q[:7], q[7], 192)
        u = v - c
        r = np.sqrt(((u @ np.linalg.inv(Q)) * u).sum(1))
        w *= ramp((r - 1.07) * 3)
    for line, r in paths(rows, 192):
        w *= ramp((cKDTree(line).query(v)[0] - r - 0.25) / 1.6)
    a, b, c = v[m.faces.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    weight = np.bincount(m.faces.ravel(), np.repeat(area, 3))
    target = -d[:, None] * n * w[:, None]
    # Sample a 3D vector field, not one independent shift per vertex.
    start = np.floor(v.min(0)) - 5
    pos = (v - start).T
    index = tuple(np.rint(pos).astype(int))
    dims = np.array(index).max(1) + 6

    def blur(values):
        grid = np.zeros(dims)
        np.add.at(grid, index, values * weight)
        return map_coordinates(gaussian_filter(grid, sigma, truncate=3), pos, order=1)

    return (
        np.stack([blur(x) for x in target.T], 1)
        / np.maximum(blur(np.ones(len(v))), 0.01)[:, None]
    )


def warp(m, d, strength):
    return Mesh(m.vertices + d * (strength / 96), m.faces)

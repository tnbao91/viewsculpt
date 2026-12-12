"""Procedural articulated silhouette for a three-view transfer test."""

import os

import numpy as np
from model_audit import inputs
from research_maps import predict
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from weighted_audit import dest

from viewsculpt import Mesh


def make():
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None], t[None, :, None], t[None, None, :]
    field = np.full((193,) * 3, 3, dtype="f")

    def capsule(p, q, a, b):
        delta = np.subtract(q, p)
        u = np.clip(
            sum((axis - pi) * di for axis, pi, di in zip((x, y, z), p, delta))
            / np.dot(delta, delta),
            0,
            1,
        )
        d = np.sqrt(
            sum((axis - pi - u * di) ** 2 for axis, pi, di in zip((x, y, z), p, delta))
        )
        np.minimum(field, d - (a + u * (b - a)), out=field)

    capsule((0, 0.03, 0), (0, 0.46, 0), 0.165, 0.21)
    capsule((0, 0.68, 0.01), (0, 0.744, 0.01), 0.159, 0.15)
    for s in [-1, 1]:
        capsule((s * 0.14, 0.475, 0), (s * 0.35, 0.235, 0.02), 0.094, 0.066)
        capsule((s * 0.35, 0.235, 0.02), (s * 0.49, -0.07, 0.08 * s), 0.068, 0.045)
        capsule((s * 0.49, -0.07, 0.08 * s), (s * 0.51, -0.139, 0.08 * s), 0.052, 0.054)
        capsule((s * 0.082, 0.04, 0), (s * 0.155, -0.425, 0.02), 0.107, 0.084)
        capsule((s * 0.155, -0.425, 0.02), (s * 0.18, -0.79, -0.045), 0.084, 0.06)
        capsule((s * 0.18, -0.79, -0.045), (s * 0.18, -0.83, 0.113), 0.069, 0.055)
    v, f, *_ = marching_cubes(gaussian_filter(-field, 0.95), 0, allow_degenerate=False)
    v = v / 96.0 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    path = dest / "figure-truth.glb"
    make().save(path)
    for v in inputs(Mesh.load(path))[:3]:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
        print(v.name, flush=True)

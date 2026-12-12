"""Conservative proposals for a broad inset with a flat central surface."""

import numpy as np
import trimesh
from body_field import native, shell
from plane_pocket import blocks, profiles
from scipy.optimize import minimize_scalar

from viewsculpt import Mesh


def propose(m, view, light):
    g = light[view.name][0]
    for block, gray in blocks(m, view):
        u, v, w, h, s, t, d = block
        if w * h < 135 or abs(s) > 0.075:
            continue
        data = profiles(m, view, block)
        if not np.isfinite(data[:, :8]).all():
            continue
        # The opposite left/right gradients must agree with an inset rather than a protrusion.
        if abs(g[0]) < 20:
            continue
        left, right = data[:2, :, 0] if g[0] < 0 else data[1::-1, :, 0]
        i = int(np.argmin(left[2:10])) + 2
        if not (
            4 <= i <= 9 and left[i] < gray - 30 and right[2 : i + 1].max() > gray + 7
        ):
            continue
        if np.any(data[:2, i + 2, 1] < -1.5):
            continue
        if abs(t) < 0.06:
            t = 0.0
        else:

            def cost(a):
                lum = (g[2] - a * g[1]) / np.sqrt(1 + a * a) + g[3]
                return (lum - gray) ** 2 + 100 * (a - t) ** 2

            t = minimize_scalar(cost, bounds=(t - 0.085, t + 0.085), method="bounded").x
        bevel = max(2, i - 2)
        top = data[2, :, 0]
        j = int(np.argmin(top[2:10])) + 2 if g[1] > 0 else i
        if g[1] > 0 and top[j] > gray - 24:
            continue
        if not 2 <= j <= 10:
            continue
        cy = v + (i - j) * 0.5
        width = w + i
        height = h + (i + j) * 0.5
        outer = d + float(np.median(data[:2, i + 2 : i + 4, 1]))
        if not np.isfinite(outer):
            continue
        yield dict(
            u=u,
            v=cy,
            width=width,
            height=height,
            slope=t,
            bevel=bevel,
            outer=outer,
            delta=outer - d,
            offset=i - j,
        )


def cut(m, view, params, depth, shift=0, expand=0, scale=1, grid=False, tolerance=1e-6):
    p = params
    slope = p["slope"]
    angle = np.arctan(slope)
    ca, sa = np.cos(angle), np.sin(angle)
    R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    width = p["width"] + expand
    height = (p["height"] + expand) / ca
    radius = p["bevel"] * scale
    center = np.array([p["u"] - 95.5, 95.5 - p["v"] + shift, p["outer"] - depth / 2])
    half = np.array([width, height, depth / 2 + 10])
    sphere = trimesh.creation.icosphere(subdivisions=3)
    points = sphere.vertices * radius + np.sign(sphere.vertices) * (half - radius)
    cutter = trimesh.convex.convex_hull(points)
    if grid:
        cutter = voxel(half, radius)
    c = center + R[:, 2] * (10 + depth * (1 - ca) / 2)
    cutter.vertices = (cutter.vertices @ R.T + c) @ view.R / 96
    return shell(
        (native(m) - native(Mesh(cutter.vertices, cutter.faces))).simplify(tolerance)
    )


def voxel(half, r):
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    a, b, c = [
        np.maximum(abs(np.arange(-np.ceil(d) - 3, np.ceil(d) + 4)) - d + r, 0).astype(
            "f"
        )
        for d in half
    ]
    field = (
        np.sqrt(a[:, None, None] ** 2 + b[None, :, None] ** 2 + c[None, None, :] ** 2)
        - r
    )
    v, f, *_ = marching_cubes(gaussian_filter(field, 0.6), 0, allow_degenerate=False)
    shape = trimesh.Trimesh(v - (np.array(field.shape) - 1) / 2, f, process=False)
    if shape.volume < 0:
        shape.invert()
    return shape


def polish(obj, v, p, view, steps=18, light=None):
    from inverse import optimize

    x, y, z = (obj.vertices @ view.R.T * 96).T
    u = x + 95.5 - p["u"]
    w = 95.5 - y - p["v"]
    margin = np.maximum(abs(u) - p["width"], abs(w) - p["height"])
    active = np.clip((4 - margin) / 3, 0, 1) * np.clip(
        (z + w * p["slope"] - p["outer"] + 21) / 4, 0, 1
    )
    if light is not None:
        active *= np.clip(1 - margin, 0, 1)
    return optimize(
        obj,
        v,
        steps=steps,
        rate=0.055,
        tether=0,
        pooled=True,
        mobility=active,
        grazing=True,
        radius=3,
        light_override=light,
    )

"""CPU reverse-mode differentiation of orthographic clay shading, fixed visibility."""

import numpy as np
from lamp import split, world
from micro_surface import light
from scipy import ndimage as nd
from scipy.sparse import coo_matrix

from viewsculpt import Mesh
from viewsculpt.clay_math import accumulate as accumulate
from viewsculpt.clay_math import backward as backward
from viewsculpt.clay_math import fragments as fragments
from viewsculpt.clay_math import grad as grad
from viewsculpt.clay_math import pooled_light
from viewsculpt.mesh import render


def calibrate(mesh, views, pooled=False):
    if pooled and split() and len(views) > 1:
        data = [calibrate(mesh, [v], True)[0] for v in views]
        if world.get() is not None:
            from lamp_world import fit_world

            return fit_world(mesh, views, data, np.asarray(world.get()))
        return data
    samples = []
    data = []
    for view in views:
        size = len(view.mask)
        img = view.rgb.mean(2)
        z, p = render(mesh.vertices * size / 2, mesh.faces, view.R, size)
        mask = nd.binary_erosion(view.mask)
        valid = mask & np.isfinite(z)
        if pooled:
            samples.append((p[valid], img[valid]))
            data.append((view.R, img, mask))
            continue
        lit, floor = light(p, img, valid)
        dark = np.array([0.0, 0.0, 0.0, floor])
        A = np.column_stack([p[valid], np.ones(valid.sum())])
        b = img[valid]
        for _ in range(5):
            litmask = A @ lit > A @ dark
            for m, g in [(litmask, lit), (~litmask, dark)]:
                if m.sum() < 60:
                    continue
                weights = 1 / np.sqrt(1 + ((A[m] @ g - b[m]) / 8) ** 2)
                g[:] = np.linalg.lstsq(
                    A[m] * weights[:, None], b[m] * weights, rcond=1e-4
                )[0]
        data.append((view.R, img, mask, lit, dark))
    if pooled:
        lit, dark = pooled_light(samples)
        return [(*x, lit, dark) for x in data]
    return data


def optimize(
    mesh,
    views,
    steps=35,
    radius=6,
    rate=0.2,
    tether=0.05,
    normal_only=False,
    grazing=False,
    pooled=False,
    mobility=None,
    edge_weight=0.0,
    diffusion=None,
    light_override=None,
):
    contours = None
    if edge_weight:
        from edge_force import distance

        contours = (edge_weight, [distance(v.mask) for v in views])
    data = calibrate(mesh, views, pooled)
    if light_override is not None:
        data = [
            (*row[:3], *light_override[view.name])
            for row, view in zip(data, views, strict=True)
        ]
    size = len(views[0].mask)
    f = mesh.faces
    start = mesh.vertices * (size / 2)
    v = start.copy()
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    deg = np.maximum(1, A.sum(1).A1[:, None])

    if diffusion is not None:
        from scipy.sparse import diags, eye
        from scipy.sparse.linalg import splu

        lap = diags(deg[:, 0]) - A
        solve = splu((eye(len(v)) + diffusion * lap).tocsc()).solve

    def smooth(x):
        if diffusion is not None:
            return solve(x)
        y = x
        for _ in range(radius):
            y = 0.18 * x + 0.82 * (A @ y) / deg
        return y

    def cross(x):
        a, b, c = x[f.T]
        return np.cross(b - a, c - a)

    ref = cross(v)
    mom = 0
    scale = 0
    for step in range(steps):
        loss, g, n = grad(v, f, data, grazing=grazing, contours=contours)
        if normal_only:
            g = (g * n).sum(1, keepdims=True) * n
        length = np.linalg.norm(g, axis=1, keepdims=True)
        g = g / np.maximum(1, length / 2200)
        d = smooth(g)
        mom = 0.75 * mom + 0.25 * d
        scale = 0.9 * scale + 0.1 * np.sum(d * d, axis=1, keepdims=True)
        dv = -smooth(mom / np.sqrt(225 + scale)) * rate * (1 - 0.75 * step / steps)
        dv += tether * ((A @ v) / deg - v) - 0.012 * (v - start)
        if mobility is not None:
            dv *= np.asarray(mobility)[:, None]
        for attempt in range(50):
            out = v + dv
            bad = (cross(out) * ref).sum(1) < 0.12 * (ref**2).sum(1)
            if not bad.any():
                break
            dv[np.unique(f[bad])] *= 0.5 if attempt < 3 else 0.0
        else:
            raise ValueError("Unresolved triangle flips")
        v = out
        if step % 10 == 0:
            print(
                step,
                round(loss),
                np.max(np.linalg.norm(v - start, axis=1)).round(3),
                flush=True,
            )
    return Mesh(v * 2 / size, f)

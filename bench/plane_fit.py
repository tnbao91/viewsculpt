"""Identify planar patches by both angular and image support."""

import numpy as np
from scipy import ndimage as nd

from viewsculpt.mesh import normals


def groups(m, view, light, tol=0.7):
    z, n = m.render(view.name, 192)
    lum = view.rgb.mean(2)
    target = max(g[2] + g[3] for g in light[view.name])
    inside = nd.binary_erosion(view.mask) & np.isfinite(z)
    count = np.bincount(np.rint(lum[inside]).astype(int), minlength=256)
    count[abs(np.arange(len(count)) - target) > 9] = 0
    peak = np.argmax(count)
    labels, total = nd.label(inside & (abs(lum - peak) <= tol))
    for i in np.argsort(np.bincount(labels.ravel())[1:])[::-1] + 1:
        mask = labels == i
        if mask.sum() < 50:
            break
        y, x = np.where(mask)
        yield (
            mask,
            z[mask],
            n[mask, 2],
            peak,
            target,
            (x.min(), y.min(), x.max(), y.max()),
        )


def detect(mesh, views, light, margin=0.65):
    v = mesh.vertices * 96
    n = normals(v, mesh.faces)
    target = np.zeros_like(v)
    patches = []
    for view in views:
        q = v @ view.R.T
        u = 95.5 + q[:, 0]
        w = 95.5 - q[:, 1]
        camera = view.R[2]
        cosine = n @ camera
        zmap = mesh.render(view.name, 192)[0]
        for mask, z, p, peak, _, box in groups(mesh, view, light):
            if (
                np.median(p) < 0.987
                or np.percentile(p, 10) < 0.9
                or np.std(z) > 2
                or nd.distance_transform_edt(mask).max() < 3
            ):
                continue
            dist = nd.distance_transform_edt(mask) - nd.distance_transform_edt(~mask)
            inside = nd.map_coordinates(dist, [w, u], order=1, cval=-5) > margin
            good = inside & (cosine > 0.88) & (abs(q[:, 2] - np.median(z)) < 2.5)
            idx = np.flatnonzero(good)
            visible = nd.map_coordinates(zmap, [w[idx], u[idx]], order=1)
            idx = idx[np.abs(q[idx, 2] - visible) < 0.65]
            if len(idx) < 12:
                continue
            target[idx] = camera
            patches.append((idx, camera, np.median(z), view.name, box))
    return target, patches


def planar(target, strength):
    mask = (target != 0).any(1)

    def prior(n):
        d = n[mask] - target[mask]
        g = np.zeros_like(n)
        g[mask] = strength * d
        return 0.5 * strength * np.sum(d * d), g

    return prior

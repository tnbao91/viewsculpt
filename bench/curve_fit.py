"""Fit thin swept tubes by comparing their projected shading in calibrated cameras."""

import numpy as np
from lamp import at, lights
from numba import njit
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize


@njit(cache=True)
def score(points, radius, light, gray, base, depth, mask, soft):
    n = len(gray)
    x0 = max(0, int(points[:, 0].min() - 2))
    y0 = max(0, int(points[:, 1].min() - 2))
    x1 = min(n, int(points[:, 0].max() + 3))
    y1 = min(n, int(points[:, 1].max() + 3))
    total = 0.0
    for j in range(y0, y1):
        for i in range(x0, x1):
            dist = 4.0
            for k in range(len(points) - 1):
                a, b = points[k], points[k + 1]
                dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                dd = dx * dx + dy * dy + 1e-8
                t = min(1.0, max(0.0, ((i - a[0]) * dx + (j - a[1]) * dy) / dd))
                u = i - a[0] - dx * t
                v = j - a[1] - dy * t
                if u * u + v * v < dist:
                    dist = u * u + v * v
                    X, Y, Z = u, -v, a[2] + t * dz
                    L = np.sqrt(dd)
                    tx, ty, tz = dx / L, -dy / L, dz / L
            if dist > (radius + soft * 2.5) ** 2:
                continue
            if Z < depth[j, i] - 2.3:
                continue
            w = 1 / (1 + np.exp((np.sqrt(dist) - radius) / soft))
            if not mask[j, i]:
                total -= w * 2
                continue
            r = max(radius, np.sqrt(dist) + 0.006)
            q = np.sqrt(max(0.0, 1 - dist / (r * r))) / np.sqrt(1 + tz * tz)
            x = X / r - tx * tz * q
            y = Y / r - ty * tz * q
            pred = max(
                light[0, 0] * x + light[0, 1] * y + light[0, 2] * q + light[0, 3],
                light[1, 0] * x + light[1, 1] * y + light[1, 2] * q + light[1, 3],
            )
            observed = gray[j, i]
            err = (pred - observed) / 18
            aerr = (base[j, i] - observed) / 18
            total += w * (
                min(2.5, np.log1p(aerr * aerr)) - min(3.0, np.log1p(err * err)) - 0.1
            )
    return total


def prepare_data(src, views):
    size = len(views[0].mask)
    light = lights(src, views)
    items = []
    for view in views:
        gray = view.rgb.mean(2)
        base = nd.median_filter(gray, 5)
        z = src.render(view.name, size)[0] + (size - 1) / 2
        items.append((view.R, np.array(at(light, view.name)), gray, base, z, view.mask))
    return items


def spline(n=25):
    return CubicSpline(np.linspace(0, 1, 5), np.eye(5), bc_type="natural")(
        np.linspace(0, 1, n)
    )


def fit(center, start, data):
    mid = (len(data[0][-1]) - 1) / 2
    B = spline()
    sign = np.array([1, -1, 1])

    def quality(p, r, soft):
        path = B @ p
        coords = (path - mid) * sign
        other = coords.copy()
        other[:, 0] = 2 * (center - mid) - coords[:, 0]
        return np.array(
            [
                [
                    score((points @ R.T) * sign + mid, r, *args, soft)
                    for R, *args in data
                ]
                for points in (coords, other)
            ]
        )

    def objective(q):
        p = q[:-1].reshape(5, 3)
        regular = 0.18 * np.sum((p - start) ** 2) + 0.35 * np.sum(
            np.diff(p - start, 2, axis=0) ** 2
        )
        return regular - quality(p, q[-1], soft).sum()

    best = None
    for offset in [0.0, 1.8]:
        p = start.copy()
        p[:, 2] += offset
        q = np.r_[p.ravel(), 0.66]
        bounds = [
            (x - b, x + b) for x, b in zip(start.ravel(), np.tile([1.2, 1.45, 4.5], 5))
        ] + [(0.38, 0.99)]
        for soft in [0.20, 0.075]:
            out = minimize(
                objective,
                q,
                method="Powell",
                bounds=bounds,
                options=dict(maxiter=6, xtol=0.025),
            )
            q = out.x
        if best is None or out.fun < best.fun:
            best = out
    p = best.x[:-1].reshape(5, 3)
    return p, best.x[-1], quality(p, best.x[-1], 0.075)

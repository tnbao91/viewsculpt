"""Orthographic clay rasterization and reverse-mode shading gradients."""

import numpy as np
from numba import njit
from scipy import ndimage as nd

from ..inputs.images import unit


def distance(mask):
    field = nd.distance_transform_edt(mask) - nd.distance_transform_edt(~mask)
    return field - 0.5 * np.sign(field)


@njit(cache=True)
def boundary(ids, bary, f, field, count):
    n = len(ids)
    g = np.zeros((count, 3))
    for j in range(n):
        for i in range(n):
            r = ids[j, i]
            if r < 0:
                continue
            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                x, y = i + di, j + dj
                if x < 0 or y < 0 or x >= n or y >= n or ids[y, x] >= 0:
                    continue
                # Signed target distance at the midpoint of a visible mask transition.
                d = 0.5 * (field[j, i] + field[y, x])
                d = max(-4.0, min(4.0, d))
                for k in range(3):
                    idx = f[r, k]
                    g[idx, 0] -= di * d * bary[j, i, k]
                    g[idx, 1] += dj * d * bary[j, i, k]
    return g


@njit(cache=True)
def fragments(p, f, n):
    z = np.full((n, n), -np.inf)
    ids = np.full((n, n), -1, np.int32)
    bary = np.zeros((n, n, 3))
    mid = (n - 1) * 0.5
    for r, (a, b, c) in enumerate(f):
        x, y = p[a, 0] + mid, p[a, 1] + mid
        u, v = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
        w, h = p[c, 0] - p[a, 0], p[c, 1] - p[a, 1]
        det = u * h - v * w
        if det <= 1e-12:
            continue
        for j in range(
            max(0, int(np.ceil(mid * 2 - y - max(0.0, v, h)))),
            min(n, int(np.floor(mid * 2 - y - min(0.0, v, h))) + 1),
        ):
            for i in range(
                max(0, int(np.ceil(x + min(0.0, u, w)))),
                min(n, int(np.floor(x + max(0.0, u, w))) + 1),
            ):
                s = ((i - x) * h - (mid * 2 - j - y) * w) / det
                t = ((mid * 2 - j - y) * u - (i - x) * v) / det
                if s < -1e-8 or t < -1e-8 or s + t > 1.00000001:
                    continue
                d = (1 - s - t) * p[a, 2] + s * p[b, 2] + t * p[c, 2]
                if d > z[j, i]:
                    ids[j, i] = r
                    z[j, i] = d
                    bary[j, i, 0] = 1 - s - t
                    bary[j, i, 1] = s
                    bary[j, i, 2] = t
    return ids, bary, z


@njit(cache=True)
def backward(p, f, N, img, mask, lit, dark, clip, grazing):
    ids, bary, z = fragments(p, f, len(img))
    gp = np.zeros_like(p)
    gn = np.zeros_like(N)
    total = 0.0
    for j in range(len(img)):
        for i in range(len(img)):
            r = ids[j, i]
            if r < 0 or not mask[j, i]:
                continue
            a, b, c = f[r]
            alpha, s, t = bary[j, i]
            x = alpha * N[a, 0] + s * N[b, 0] + t * N[c, 0]
            y = alpha * N[a, 1] + s * N[b, 1] + t * N[c, 1]
            q = alpha * N[a, 2] + s * N[b, 2] + t * N[c, 2]
            mag = max(1e-9, np.sqrt(x * x + y * y + q * q))
            x, y, q = x / mag, y / mag, q / mag
            g = lit
            if (
                x * (lit[0] - dark[0])
                + y * (lit[1] - dark[1])
                + q * (lit[2] - dark[2])
                + lit[3]
                < dark[3]
            ):
                g = dark
            d = x * g[0] + y * g[1] + q * g[2]
            e = d + g[3] - img[j, i]
            h = np.sqrt(1 + (e / clip) ** 2)
            total += clip**2 * (h - 1)
            factor = e / (h * mag)
            # Frozen per-pixel trust weights, excluded from loss differentiation.
            if grazing:
                factor *= min(1.0, max(0.0, (q - 0.15) / 0.6)) ** 2
            gx, gy, gz = (
                (g[0] - d * x) * factor,
                (g[1] - d * y) * factor,
                (g[2] - d * q) * factor,
            )
            ds = (
                (N[b, 0] - N[a, 0]) * gx
                + (N[b, 1] - N[a, 1]) * gy
                + (N[b, 2] - N[a, 2]) * gz
            )
            dt = (
                (N[c, 0] - N[a, 0]) * gx
                + (N[c, 1] - N[a, 1]) * gy
                + (N[c, 2] - N[a, 2]) * gz
            )
            u, v = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
            w, h = p[c, 0] - p[a, 0], p[c, 1] - p[a, 1]
            det = u * h - v * w
            dx = (ds * h - dt * v) / det
            dy = (dt * u - ds * w) / det
            for k in range(3):
                ix = f[r, k]
                weight = bary[j, i, k]
                gn[ix, 0] += weight * gx
                gn[ix, 1] += weight * gy
                gn[ix, 2] += weight * gz
                gp[ix, 0] -= weight * dx
                gp[ix, 1] -= weight * dy
    return total, gp, gn


def accumulate(f, values, count):
    return np.stack(
        [np.bincount(f.ravel(), np.repeat(d, 3), minlength=count) for d in values.T],
        axis=1,
    )


def grad(v, f, data, clip=16.0, grazing=False, contours=None, normal_prior=None):
    a, b, c = v[f.T]
    area = accumulate(f, np.cross(b - a, c - a), len(v))
    n = unit(area)
    value = 0.0
    gv = np.zeros_like(v)
    gn = np.zeros_like(v)
    for index, (R, *inputs) in enumerate(data):
        loss, dp, dn = backward(v @ R.T, f, n @ R.T, *inputs, clip, grazing)
        if contours is not None and index < len(contours[1]):
            strength, fields = contours
            ids, bary, _ = fragments(v @ R.T, f, len(fields[index]))
            dp += strength * boundary(ids, bary, f, fields[index], len(v))
        gv += dp @ R
        gn += dn @ R
        value += loss
    if normal_prior is not None:
        penalty, gradient = normal_prior(n)
        value += penalty
        gn += gradient
    dn = (gn - (gn * n).sum(1, keepdims=True) * n) / np.maximum(
        np.linalg.norm(area, axis=1, keepdims=True), 1e-8
    )
    g = dn[f.T].sum(0)
    gb, gc = np.cross(c - a, g), np.cross(g, b - a)
    for i, d in enumerate((-gb - gc, gb, gc)):
        for k in range(3):
            gv[:, k] += np.bincount(f[:, i], d[:, k], minlength=len(v))
    return value, gv, n


def light(p, gray, inside):
    # Robustly fit affine shading on lit pixels, with a separate shadow floor.
    values = gray[inside]
    A = np.column_stack((p[inside], np.ones(len(values))))
    floor = np.percentile(values, 4)
    weight = (values > floor + 6).astype(float)
    for _ in range(4):
        c = np.linalg.lstsq(A * weight[:, None], values * weight, rcond=1e-4)[0]
        residual = values - A @ c
        weight = (values > floor + 6) / np.sqrt(1 + (residual / 10) ** 2)
    return c, floor


def pooled_light(samples):
    if sum(len(row[1]) for row in samples) < 100:
        raise ValueError("Insufficient overlapping pixels for clay lighting")
    p, b = [np.concatenate(x) for x in zip(*samples)]
    lit, floor = light(p, b, np.ones(len(b), bool))
    A = np.column_stack([p, np.ones(len(p))])
    dark = np.array([0.0, 0.0, 0.0, floor])
    for _ in range(6):
        keep = A @ lit > A @ dark
        for m, g in [(keep, lit), (~keep, dark)]:
            if m.sum() < 100:
                continue
            X = A[m]
            weights = 1 / (1 + ((X @ g - b[m]) / 8) ** 2)
            reg = (
                np.diag([0.02, 0.02, 0.002, 0.001] if g is dark else [0.0001] * 4)
                * weights.sum()
            )
            prior = np.array([0.0, 0.0, 0.0, floor]) if g is dark else g
            g[:] = np.linalg.solve(
                X.T @ (weights[:, None] * X) + reg,
                X.T @ (weights * b[m]) + reg @ prior,
            )
    return lit, dark

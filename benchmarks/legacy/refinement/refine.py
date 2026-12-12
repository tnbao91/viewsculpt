"""Visibility-aware surface fitting using only supplied observations."""

import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix

from ..geometry.volume import signed
from ..mesh import normals, render
from .inverse import recover


def basis(p):
    x, y, z = p.transpose(2, 0, 1)
    return np.stack(
        (x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1, np.ones_like(x)),
        axis=-1,
    )


def lookup(field, uv):
    return nd.map_coordinates(field, uv, order=1, mode="nearest")


def displacement(view, v, f, N, detail):
    R = view.R
    n = len(view.mask)
    m = (n - 1) * 0.5
    z, p = render(v, f, R, n, N)
    seen = np.isfinite(z)
    shared = seen & view.mask
    if shared.sum() < 12:
        raise ValueError(f"Insufficient overlap for {view.name}")
    inside = nd.binary_erosion(shared, iterations=2)
    if inside.sum() < 10:
        inside = shared
    xyz = v @ R.T
    uv = [m - xyz[:, 1], m + xyz[:, 0]]
    dist = nd.gaussian_filter(signed(seen), 1.0)
    target = nd.gaussian_filter(signed(view.mask), 1.0)
    dy, dx = np.gradient(dist)
    shift = np.clip(target - dist, -2.5, 2.5) * np.exp(-((dist / 4) ** 2))
    weight = N @ R[2]
    rim = lookup(shift, uv) * np.clip((0.75 - np.abs(weight)) / 0.45, 0, 1)
    correction = np.outer(-lookup(dx, uv) * rim, R[0]) + np.outer(
        lookup(dy, uv) * rim, R[1]
    )
    vis = np.clip((weight - 0.14) / 0.5, 0, 1) * np.clip(
        1.3 - np.abs(xyz[:, 2] - lookup(np.where(seen, z, -n), uv)) * 0.62, 0, 1
    )
    A = basis(p)
    gray = view.rgb @ [0.299, 0.587, 0.114]
    C = np.linalg.lstsq(A[inside], gray[inside], rcond=1e-4)[0]
    residual = gray - A @ C
    confidence = nd.gaussian_filter(inside.astype(float), 0.85) * np.clip(
        (p[:, :, 2] - 0.18) / 0.45, 0, 1
    )
    delta = np.zeros_like(p[:, :, :2])
    err = 0.0
    if view.normal is not None:

        def slope(a):
            return a[:, :, :2] * [-1, 1] / np.maximum(0.38, a[:, :, 2:])

        delta = (
            np.clip(slope(view.normal) - slope(p), -1.4, 1.4) * confidence[:, :, None]
        )
        err = float(
            np.mean(
                np.arccos(
                    np.clip(np.sum(p[inside] * view.normal[inside], axis=1), -1, 1)
                )
            )
        )
    shape = recover(p, C * detail, residual * detail, confidence, delta)
    # Allow larger smooth shape changes than changes from shading alone.
    if view.normal is not None:
        k = 2j * np.pi * np.fft.fftfreq(n)
        D = -k * np.fft.fft2(delta[:, :, 0]) - k[:, None] * np.fft.fft2(delta[:, :, 1])
        dz = np.fft.ifft2(D / (0.09**2 - k * k - k[:, None] ** 2)).real
        shape += 0.48 * nd.gaussian_filter(dz, 2.0)
    dz = np.clip(shape * 1.15, -1.35, 1.35) * confidence
    iou = shared.sum() / (seen | view.mask).sum()
    band = (nd.gaussian_filter(residual, 0.65) - nd.gaussian_filter(residual, 3))[
        inside
    ]
    cost = 4 * (1 - iou) + err + detail * float(np.mean(abs(band))) / 32
    return (
        correction,
        np.outer(lookup(dz, uv) * vis, R[2]),
        vis,
        float(cost),
        float(iou),
    )


def refine(v, f, views, steps, detail):
    if not steps:
        return v, []
    source_idx = f.ravel()
    J = np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix(
        (np.ones(len(source_idx)), (source_idx, J)), shape=(len(v), len(v))
    ).tocsr()
    count = np.maximum(1, adj.sum(1).A)

    def cross(a):
        x, y, z = a[f.T]
        return np.cross(y - x, z - x)

    for _ in range(3):
        avg = (adj @ v) / count - v
        N = normals(v, f)
        v = v + 0.42 * (avg - 0.96 * (avg * N).sum(1, keepdims=True) * N)
    orig = cross(v)
    best = np.inf
    history = []
    chosen = v.copy()
    start = v.copy()
    for step in range(steps + 1):
        N = normals(v, f)
        rim = np.zeros_like(v)
        move = np.zeros_like(v)
        w = np.zeros(len(v))
        costs = []
        scores = {}
        for view in views:
            a, b, c, loss, iou = displacement(view, v, f, N, detail)
            rim += a
            move += b
            w += c
            costs.append(loss)
            scores[view.name] = iou
        loss = float(np.mean(costs))
        history.append(dict(step=step, cost=loss, iou=scores))
        if loss < best:
            chosen = v.copy()
            best = loss
        if step == steps:
            break
        d = (
            v
            - start
            + move / np.maximum(1, w[:, None])
            + 0.52 * rim / np.sqrt(len(views))
        )
        d += 0.39 * ((adj @ d) / count - d)
        for _ in range(40):
            bad = (orig * cross(start + d)).sum(1) < 0.05 * (orig * orig).sum(1)
            if not bad.any():
                break
            if _ < 25:
                d[f[bad]] = d[f[bad]].mean(1, keepdims=True)
            else:
                d[f[bad].ravel()] *= 0.25
        else:
            break
        v = start + d
    return chosen, history


def paint(v, f, views):
    from scipy.spatial import cKDTree

    N = normals(v, f)
    rgb = np.zeros_like(v)
    total = np.zeros(len(v))
    for view in views:
        n = len(view.mask)
        m = (n - 1) * 0.5
        R = view.R
        z, _ = render(v, f, R, n, N)
        x, y, d = (v @ R.T).T
        uv = [m - y, m + x]
        weight = np.maximum(0, N @ R[2]) ** 3 * lookup(view.mask.astype(float), uv)
        weight *= np.clip(
            1.5 - np.abs(d - lookup(np.where(np.isfinite(z), z, -n), uv)), 0, 1
        )
        _, idx = nd.distance_transform_edt(~view.mask, return_indices=True)
        col = view.rgb[tuple(idx)]
        rgb += (
            weight[:, None]
            * np.array([lookup(c.astype(float), uv) for c in col.transpose(2, 0, 1)]).T
        )
        total += weight
    ok = total > 1e-5
    if not ok.any():
        raise ValueError("No colors visible")
    rgb[ok] /= total[ok, None]
    rgb[~ok] = rgb[ok][cKDTree(v[ok]).query(v[~ok])[1]]
    return np.round(rgb).clip(0, 255).astype("uint8")

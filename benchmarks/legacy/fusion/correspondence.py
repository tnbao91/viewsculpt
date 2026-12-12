"""Pair orthogonal support intervals and track contacts across occlusions."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy import ndimage as nd

from ..geometry.legtrace import extend_tip, profiles, runs


@lru_cache(maxsize=25)
def assignments(a, b):
    """Cover every band. At most two supports can share one interval."""
    return [
        p
        for p in product(range(b), repeat=a)
        if len(set(p)) == b and all(p.count(k) <= 2 for k in range(b))
    ]


def rows(data, top, j):
    A, B = [runs(m[j]) for m, d in data]
    if (
        min(len(A), len(B)) == 0
        or max(len(A), len(B)) > 5
        or max(np.diff(A).max(), np.diff(B).max()) > len(top) * 0.17
    ):
        return []
    if len(B) > len(A):
        return [(z, x, t, s) for x, z, s, t in rows(data[::-1], top.T, j)]
    a, b = len(A), len(B)
    if a > 2 * b:
        return []

    def cost(d, src, tgt):
        y = np.array([np.median(d[:, j, start:r], axis=1) for start, r in src])
        c = tgt.mean(1) - 0.5
        span = np.ptp(c)
        pred = (y - y.min(0)) / np.maximum(1, np.ptp(y, axis=0)) * span + c[0]
        return np.mean(
            abs(pred[:, None, :] - c[None, :, None])
            * np.minimum(1, np.ptp(y, axis=0) / max(span * 0.55, 1)),
            axis=2,
        )

    C = cost(data[0][1], A, B) + cost(data[1][1], B, A).T
    C += np.where(
        top[np.int32(A.mean(1))[:, None], np.int32(B.mean(1))[None, :]], 0, 100
    )
    order = assignments(a, b)
    best = min(order, key=lambda p: sum(C[i, k] for i, k in enumerate(p)))
    result = []
    for i, k in enumerate(best):
        start, r = A[i]
        lo, hi = B[k]
        x = (start + r - 1) / 2
        z = (lo + hi - 1) / 2
        wz = hi - lo
        if best.count(k) == 2:
            wz = min(hi - lo, max(r - start, 0.55 * (hi - lo)))
            side = data[1][1][:, j, lo:hi]
            delta = np.mean(side[:, -2:]) - np.mean(side[:, :2])
            early = (best.index(k) == i) == (delta > 0)
            z = lo + (wz - 1) / 2 if early else hi - (wz + 1) / 2
        result.append((x, z, r - start, wz))
    return result


def plan(views):
    data, top = profiles(views)
    n = len(top)
    items = []
    for j in range(int(0.75 * n)):
        g = rows(data, top, j)
        if not g and items and items[-1]:
            break
        items.append(g)
    if not items:
        return None
    nlegs = max(map(len, items))
    if nlegs < 3:
        return None
    starts = [j for j, g in enumerate(items) if len(g) == nlegs]
    if len(starts) < n * 0.10:
        return None

    # Choose medoid assignment over all full rows.
    def distance(p, q):
        return (
            np.linalg.norm(np.array(p)[:, None, :2] - np.array(q)[None, :, :2], axis=2)
            .min(1)
            .mean()
        )

    seed = min(
        starts,
        key=lambda j: np.mean([distance(items[j], items[k]) for k in starts[::4]]),
    )
    info = dict(seed=seed, contacts=nlegs, rows=len(starts))
    for step in [-1, 1]:
        prev = items[seed]
        for j in range(seed + step, len(items) if step > 0 else -1, step):
            if not items[j]:
                break
            active = []
            X, Z = [runs(m[j]) for m, d in data]
            for x, z, s, t in prev:

                def band(v, A):
                    dist = np.maximum(A[:, 0] - v, v - A[:, 1] + 1)
                    return np.argmin(dist) if np.min(dist) < n * 0.035 else -1

                u, w = band(x, X), band(z, Z)
                if u >= 0 and w >= 0:
                    active.append((u, w, x, z, s, t))
            if not active:
                break
            g = []
            for p in active:

                def fit(k, bands):
                    others = [a for a in active if a[k] == p[k]]
                    start, r = bands[p[k]]
                    if len(others) == 1:
                        return (start + r - 1) / 2, r - start
                    other = (Z, X)[k][p[1 - k]]
                    width = min(r - start, max((r - start) * 0.53, other[1] - other[0]))
                    return (
                        start + (width - 1) / 2
                        if p[2 + k] == min(a[2 + k] for a in others)
                        else r - (width + 1) / 2
                    ), width

                x, s = fit(0, X)
                z, t = fit(1, Z)
                g.append((x, z, s, t))
            prev = items[j] = g
    return data, top, items, info


def trace(field, plan):
    data, top, items, info = plan
    n = len(field)
    a = field.transpose(1, 0, 2)
    fixed = a.copy()
    x, z = np.ogrid[:n, :n]
    for j, g in enumerate(items):
        if not g:
            continue
        b = np.full((n, n), -3.0)
        for cx, cz, s, t in g:
            b = np.maximum(
                b, (1 - np.hypot((x - cx) * 2 / s, (z - cz) * 2 / t)) * min(s, t) / 2
            )
        hull = data[0][0][j, :, None] & data[1][0][j, None, :] & top
        fixed[j] = np.where(hull, np.minimum(b, 3), -3)
    if items and items[-1]:
        for j in range(len(items), min(n, len(items) + int(0.055 * n))):
            hull = data[0][0][j, :, None] & data[1][0][j, None, :] & top
            for cx, cz, s, t in items[-1]:
                value = (
                    (1 - np.hypot((x - cx) * 2 / s, (z - cz) * 2 / t)) * min(s, t) / 2
                )
                fixed[j] = np.where(
                    hull, np.maximum(fixed[j], np.minimum(value, 3)), fixed[j]
                )
    a += nd.gaussian_filter(fixed - a, [1.25, 0.85, 0.85])
    extend_tip(field, data, top)
    labels, c = nd.label(field > 0)
    sizes = np.bincount(labels.ravel())[1:]
    if len(sizes) > 1 and sizes.max() > 0.99 * sizes.sum():
        field[(labels != 0) & (labels != sizes.argmax() + 1)] = -1


def agreement(mesh, views):
    """Evaluate held-out shading, normal deviation and relative depth."""
    from .clay import measure

    n = len(views[0].mask)
    samples = []
    for v in views:
        z, g = mesh.render(v.name, n)
        inside = nd.binary_erosion(v.mask) & np.isfinite(z)
        if inside.sum() < 50:
            raise ValueError("Insufficient common support")
        a, b = v.depth[inside], z[inside]
        a = a - np.median(a)
        scale = np.clip(np.std(b) / max(1, np.std(a)), 0.45, 2)
        residual = b - a * scale
        residual -= np.median(residual)
        angle = np.arccos(np.clip((g[inside] * v.normal[inside]).sum(1), -1, 1))
        samples.append([np.mean(np.minimum(abs(residual), n * 0.15)), np.mean(angle)])
    depth, normal = np.mean(samples, 0)
    photo = measure(mesh, views) / sum(v.mask.sum() for v in views)
    return dict(depth=float(depth), normal=float(normal), shading=float(photo))


def improves(before, after):
    # Depth ordering is unreliable where two feet share a silhouette.
    # Allow a bounded disagreement only with a strong lighting gain.
    return (
        after["normal"] < 0.99 * before["normal"]
        and after["shading"] < 0.96 * before["shading"]
        and (
            after["depth"] <= 1.05 * before["depth"]
            or (
                after["depth"] <= 1.30 * before["depth"]
                and after["shading"] < 0.8 * before["shading"]
            )
        )
    )

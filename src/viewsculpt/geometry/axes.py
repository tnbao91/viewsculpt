"""Fit straight supports and a tilted planar cap to registered silhouettes."""

from itertools import permutations

import numpy as np
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from ..fusion.correspondence import profiles, runs
from ..mesh import Mesh
from .volume import signed


def plane(m):
    """Estimate a slab slope, upper intercept and thickness from a side mask."""
    n = len(m)
    x = np.flatnonzero(m.any(0))
    if len(x) < 0.35 * n:
        return
    y = n - 0.5 - np.argmax(m[::-1, x], axis=0)
    ok = y > y.max() - n * 0.32
    if ok.sum() < n * 0.35:
        return
    # Find the longest nearly linear portion of the upper contour.
    slopes = np.linspace(-0.48, 0.48, 97)
    residual = y[None, :] - slopes[:, None] * x
    bins = np.rint(residual * 0.5).astype(int) + n
    votes = np.array([np.bincount(r, minlength=2 * n + 1) for r in bins])
    i, j = np.unravel_index(votes.argmax(), votes.shape)
    keep = ok & (abs(residual[i] - (j - n) * 2) < 1.5)
    if keep.sum() < n * 0.24:
        return
    for _ in range(3):
        a, b = np.polyfit(x[keep], y[keep], 1)
        keep = ok & (abs(y - a * x - b) < 0.76)
        if keep.sum() < n * 0.23:
            return
    h = [runs(m[:, i])[-1] for i in x[keep]]
    t = np.diff(h).ravel()
    w = np.percentile(t, 25)
    good = abs(t - w) < 1.6
    if good.sum() < 0.09 * n or not 0.03 * n < w < 0.24 * n:
        return
    return (np.mean(abs(y[keep] - a * x[keep] - b)), a, b, np.median(t[good]))


def fit(vs, info, *, occluded=False, aperture=False, photometric=False):
    """Build an unvalidated candidate. Callers must check topology and evidence."""
    data, top = profiles(vs)
    n = len(top)
    options = [(p, i) for i, (m, d) in enumerate(data) if (p := plane(m)) is not None]
    if not options:
        raise ValueError("plane")
    # The profile aligned to the slope sees the true slab thickness.
    (_, a, b, h), axis = min(options, key=lambda pair: pair[0][3])
    end = int(min((a * np.flatnonzero(data[axis][0].any(0)) + b - h)))
    start = max(np.argmax(m.any(1)) for m, d in data)
    if not start < end < n:
        raise ValueError("Invalid support range")
    bands = [[runs(m[j]) for j in range(start, end)] for m, d in data]
    if end - start < n * 0.18:
        raise ValueError("height")
    k = int(np.median([max(len(u), len(v)) for u, v in zip(*bands)]))
    if not (2 if occluded else 3) <= k <= 5:
        raise ValueError("count")
    widths = [r - left for band in bands for g in band if len(g) == k for left, r in g]
    if not widths:
        raise ValueError("Inconsistent support count")
    width = np.median(widths)
    order = None
    if photometric and k != 2:
        raise ValueError("Expected two paired intervals")
    if occluded and k == 2:
        if photometric:
            from .lighting_profile import profile as split
        else:
            from ..refinement.seams import split

        if abs(a) > 0.03:
            raise ValueError("Uncalibrated oblique seam")
        width, order, votes = split(vs, start, end)
        info["score_gaps" if photometric else "seams"] = list(map(float, votes))
        k = 4
    elif occluded and k < 5:
        # A persistent double-width run can hide two axes in BOTH projections.
        wide = [
            np.mean([np.any(np.diff(g) > 1.65 * width) for g in band]) for band in bands
        ]
        if min(wide) > 0.5:
            k += 1
            info["double"] = True

    if (
        occluded
        and not aperture
        and order is None
        and not info.get("double")
        and not info.get("retry")
    ):
        raise ValueError("No additional support evidence")

    # Fit in both image planes independently. A merged interval may carry two axes.
    def lines(band, m):
        obs = []
        for j, g in enumerate(band, start):
            values = []
            for left, r in g:
                if len(g) < k and (
                    1.04 * width < r - left < 2.35 * width
                    and r - left == np.diff(g).max()
                ):
                    values.extend([left + (width - 1) / 2, r - (width + 1) / 2])
                elif 0.65 * width <= r - left <= 1.4 * width:
                    values.append((left + r - 1) / 2)
            if len(values) == k:
                obs.append([j, *values])
        if len(obs) < n * 0.12:
            raise ValueError("rows")
        obs = np.array(obs)
        p = np.polyfit(obs[:, 0], obs[:, 1:], 1)
        for _ in range(3):
            delta = abs(obs[:, 1:] - obs[:, 0, None] * p[0] - p[1]).max(1)
            valid = delta < max(1.35, np.median(delta) * 1.5)
            if valid.sum() < n * 0.105:
                raise ValueError("linear")
            p = np.polyfit(obs[valid, 0], obs[valid, 1:], 1)
        if np.median(delta) > 0.85:
            raise ValueError("linear")
        y = np.arange(n)
        c = p[0, :, None] * y + p[1, :, None]
        foot = np.argmax(m[y, np.clip(c.round().astype(int), 0, n - 1)], axis=1)
        return c, foot, p[0]

    X, u, dx = lines(bands[0], data[0][0])
    Z, v, dz = lines(bands[1], data[1][0])
    if (
        min(X[:, end].min(), Z[:, end].min()) < 0
        or max(X[:, end].max(), Z[:, end].max()) > n - 1
    ):
        raise ValueError("extent")

    # Match lines by base height, relative depth on each side, and roof visibility.
    def ranks(c, d):
        j = np.arange((start + end) // 2, end)
        y = d[:, j, np.clip(c[:, j].round().astype(int), 0, n - 1)].mean(2)
        return (y - y.mean(1, keepdims=True)) / np.maximum(
            1, np.ptp(y, axis=1, keepdims=True)
        )

    rx, rz = ranks(X, data[0][1]), ranks(Z, data[1][1])

    def cost(perm):
        j = np.array(perm)
        return (
            np.minimum(abs(u - v[j]), 6).sum()
            + 3 * (abs(rx - ranks_z[j]).sum() + abs(rz[:, j] - ranks_x).sum())
            + 20
            * (~top[X[:, end].round().astype(int), Z[j, end].round().astype(int)]).sum()
            + abs(dx * (X[:, end] - n / 2) + dz[j] * (Z[j, end] - n / 2)).sum() * 0.01
        )

    def normalize(c):
        q = c[:, (start + end) // 2]
        return (q - q.mean()) / max(1, np.ptp(q))

    ranks_z, ranks_x = normalize(Z), normalize(X)
    perm = np.array(min(permutations(range(k)), key=cost))
    if order is not None:
        from ..refinement.seams import pair

        at = (start + end) // 2
        if max(abs(dx).max(), abs(dz).max()) > 0.025:
            raise ValueError("Nonparallel support pair")
        perm = pair(X[:, at], Z[:, at], order)
    Z = Z[perm]
    info.update(
        slope=float(a), axis=axis, thickness=float(h), supports=k, width=float(width)
    )
    x, z = np.ogrid[:n, :n]
    q = (x, z)[axis]
    roof = q * a + b
    # Restrict the body to its mid-plane extent before deprojecting thickness.
    bounds = []
    for i, (m, d) in enumerate(data):
        if i == axis:
            ids = np.arange(n)
            level = np.clip(np.rint(a * ids + b - h / 2).astype(int), 0, n - 1)
            valid = m[level, ids]
        else:
            level = round(a * n / 2 + b - h / 2)
            if not 0 <= level < n:
                raise ValueError("Invalid midplane")
            valid = m[level]
        spans = runs(valid)
        if not len(spans):
            raise ValueError("No midplane")
        lo, hi = max(spans, key=lambda t: t[1] - t[0])
        bounds.append(((lo + hi - 1) / 2, (hi - lo) / 2))
    pad = abs(a) * h / (1 + a * a) / 2
    radii = np.array([r for _, r in bounds])
    radii[axis] -= pad
    if min(radii) <= 0:
        raise ValueError("extent")
    coords = [x - bounds[0][0], z - bounds[1][0]]

    def ellipse(pos):
        return (1 - np.hypot(pos[0] / radii[0], pos[1] / radii[1])) * min(radii)

    pos = coords.copy()
    pos[axis] = np.maximum(0, abs(coords[axis]) - pad)
    disk = ellipse(pos) >= 0
    if not disk.any():
        raise ValueError("Empty footprint")
    overlap = (disk & top).sum() / disk.sum()
    round_cap = overlap > 0.975 and disk.sum() > 0.74 * top.sum()
    info["elliptical"] = bool(round_cap)
    holes = nd.binary_fill_holes(top) & ~top
    if aperture:
        if nd.label(holes)[1] != 1 or holes.sum() < 0.001 * n * n:
            raise ValueError("No isolated aperture")
        round_cap = False
        info.update(elliptical=False, aperture=True)
    elif np.any(holes):
        raise ValueError("Top contains a hole")
    raw = nd.gaussian_filter(signed(top), 1.25)
    shift = [0, 0]
    shift[axis] = pad
    body = np.minimum(
        nd.shift(raw, shift, order=1, cval=-3),
        nd.shift(raw, [-v for v in shift], order=1, cval=-3),
    )
    field = np.full((n, n, n), -3, dtype="f")
    for j in range(start, n):
        mask = data[0][0][j, :, None] & data[1][0][j, None, :] & top
        if not mask.any():
            continue
        slab = np.minimum(roof - j, j - roof + h)
        offset = a * (j - roof + h / 2) / (1 + a * a)
        if round_cap:
            pos = coords.copy()
            pos[axis] = pos[axis] + offset
            shape = ellipse(pos)
        else:
            shape = nd.map_coordinates(
                body,
                np.broadcast_arrays(
                    x + (offset if axis == 0 else 0), z + (offset if axis == 1 else 0)
                ),
                order=1,
                cval=-3,
            )
        val = np.minimum(shape, slab)
        for i in range(k):
            if j < max(u[i], v[perm[i]]) - 3:
                continue
            limb = (width - 0.28) * 0.5 - np.hypot(
                (x - X[i, j]) / np.hypot(1, dx[i]),
                (z - Z[i, j]) / np.hypot(1, dz[perm[i]]),
            )
            limb = np.minimum(
                limb,
                j
                - max(u[i], v[perm[i]])
                + 0.7
                - a * (q - (X if axis == 0 else Z)[i, j]),
            )
            val = np.maximum(val, np.minimum(limb, roof - j))
        # Truncate only outside the visual hull. Use a small step across
        # the contour so smoothing keeps the analytic profile in the interior.
        field[:, j, :] = np.clip(np.where(mask, val, np.minimum(val, -0.58)), -3, 3)
    field = nd.gaussian_filter(field, 0.92)
    # Keep rasterization at float32 precision away from zero-area faces.
    field = np.copysign(np.maximum(abs(field), 0.003), field)
    pts, f, *_ = marching_cubes(field, 0, allow_degenerate=False)
    return Mesh((pts - (n - 1) / 2) * 2 / n, f[:, ::-1].copy())

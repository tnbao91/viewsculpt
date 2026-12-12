"""Track narrow supports through partial occlusions in registered views."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.tracks import runs
from .volume import lifted


def profiles(vs):
    data = []
    for ax in (2, 0):
        ds = []
        for v in vs:
            if not v.R[2, ax]:
                continue

            def p(a):
                b = lifted(a, v.R).squeeze(ax)
                return b.T if ax == 2 else b

            ds.append((p(v.mask), p(v.depth) * v.R[2, ax]))
        data.append((ds[0][0] & ds[1][0], np.stack([q[1] for q in ds])))
    top = next(lifted(v.mask, v.R).squeeze(1) for v in vs if v.name == "top")
    return data, top


def detect(views, *, fragmented=False):
    data, top = profiles(views)
    n = len(top)
    best = None
    for swap in [False, True]:
        order = data[::-1] if swap else data
        roof = top.T if swap else top
        rows = []
        for j in range(int(n * 0.7)):
            X, Z = [runs(m[j]) for m, _ in order]
            if (
                not (2 if fragmented else 3) <= len(X) <= 8
                or not 2 <= len(Z) <= 8
                or max(np.diff(X).max(), np.diff(Z).max()) > n * 0.15
            ):
                continue
            g = solve(order, j)
            if not all(roof[round(x), round(z)] for x, z, *_ in g):
                continue
            if fragmented:
                # A broken model may have distinct feet in both projections.
                # Require a match for every interval, including the smaller
                # ones, and enough depth range to order the contacts.
                if len(g) < max(3, len(X), len(Z)):
                    continue
                if not all(
                    any(a <= q[k] < b for q in g)
                    for k, bands in enumerate((X, Z))
                    for a, b in bands
                ):
                    continue
                m, d = order[0]
                span = np.ptp(Z.mean(1))
                limits = np.percentile(d[:, j, m[j]], [3, 97], axis=1)
                if np.min(limits[1] - limits[0]) < 0.32 * span:
                    continue
            elif len(g) <= len(Z) or len(g) < len(X):
                continue
            rows.append(j)
        if (
            len(rows) >= 0.10 * n
            and rows[-1] - rows[0] + 1 <= 1.6 * len(rows)
            and (best is None or len(rows) > best[2]["rows"])
        ):
            best = (
                order,
                roof,
                dict(swap=swap, rows=len(rows), first=rows[0], last=rows[-1]),
            )
    return best


def solve(data, j):
    (m, d), (w, _) = data
    x, z = runs(m[j]), runs(w[j])
    if min(len(x), len(z)) < 1:
        return []
    # Map the two relative depth ranges onto the known transverse span.
    centers = z.mean(1) - 0.5
    span = np.ptp(centers)
    if span < 1:
        if len(x) != 1 or max(np.diff(x).max(), np.diff(z).max()) > len(w) * 0.15:
            return []
        return [
            (x.mean() - 0.5, z.mean() - 0.5, *[float(np.diff(a)[0, 0]) for a in (x, z)])
        ]
    a = d[:, j, :]
    lo, hi = np.percentile(a[:, m[j]], [3, 97], axis=1)
    p = (a - lo[:, None]) / np.maximum(hi - lo, 1)[:, None] * span + centers[0]
    chosen = []
    for start, r in x:
        q = p[:, start:r]
        if r - start > len(w) * 0.15:
            continue
        # two complementary depths at a sharp occlusion
        label = abs(q[:, :, None] - centers).argmin(2)
        k = np.argmax(np.bincount(label.ravel()))
        if (
            (hi - lo).min() > 0.35 * span
            and np.ptp(q, axis=1).min() > 0.52 * span
            and np.ptp(a[:, start:r], axis=1).min() > 0.15 * len(w)
        ):
            for h in [0, len(z) - 1]:
                use = np.flatnonzero((label == h).any(0)) + start
                if len(use) >= 2:
                    chosen.append((use.mean(), len(use), h, np.mean(q[label == h])))
        else:
            chosen.append(((start + r - 1) * 0.5, r - start, k, np.median(q)))
    result = []
    for cx, s, k, dep in chosen:
        left, right = z[k]
        if right - left > len(w) * 0.15:
            continue
        other = [q for q in chosen if q[2] == k]
        if len(other) == 1:
            cz = centers[k]
            wz = right - left
        elif len(other) == 2:
            wz = min(right - left, max(s, (right - left) * 0.58))
            side = data[1][1][:, j, left:right]
            delta = np.mean(side[:, -2:], axis=1) - np.mean(side[:, :2], axis=1)
            early = (dep, cx) == min((o[3], o[0]) for o in other)
            if abs(delta.mean()) > 4:
                early = (cx == min(o[0] for o in other)) == (delta.mean() > 0)
            cz = left + (wz - 1) / 2 if early else right - (wz + 1) / 2
        else:
            continue
        result.append((cx, cz, s, wz))
    return result


def modify(field, plan):
    data, top, info = plan
    if info["swap"]:
        field = field.transpose(2, 1, 0)
    n = len(field)
    a = field.transpose(1, 0, 2)
    fixed = a.copy()
    x, z = np.ogrid[:n, :n]
    # Carry a missing track upwards until it joins the body.
    prev = []
    for j in range(n):
        g = solve(data, j)
        if j > n * 0.72:
            break
        X, Z = [runs(m[j]) for m, _ in data]
        if not len(X) or not len(Z):
            prev = []
            continue
        if len(prev) >= 3 and any(np.diff(q).max() > n * 0.13 for q in (X, Z)):
            g = [
                item
                for item in g
                if any(
                    np.hypot(item[0] - u, item[1] - v) < n * 0.055 for u, v, *_ in prev
                )
            ]
        for cx, cz, s, t in prev:
            if any(np.hypot(cx - u, cz - v) < n * 0.05 for u, v, *_ in g):
                continue
            x0, x1 = X[np.argmin(abs(X.mean(1) - cx))]
            z0, z1 = Z[np.argmin(abs(Z.mean(1) - cz))]
            if (
                max(x0 - cx, cx - x1, z0 - cz, cz - z1) > 3
                or min(x1 - x0, z1 - z0) > n * 0.135
            ):
                continue
            u = np.clip(cx, x0 + s * 0.5, x1 - s * 0.5)
            v = np.clip(cz, z0 + t * 0.5, z1 - t * 0.5)
            if z1 - z0 < n * 0.12:
                v = (z0 + z1 - 1) * 0.5
            if x1 - x0 < n * 0.06:
                u = (x0 + x1 - 1) * 0.5
            g.append((u, v, s, t))
        prev = g
        if not g:
            continue

        b = np.full((n, n), -3.0, dtype="f")
        for cx, cz, s, t in g:
            b = np.maximum(
                b, (1 - np.hypot((x - cx) * 2 / s, (z - cz) * 2 / t)) * min(s, t) / 2
            )
        hull = data[0][0][j, :, None] & data[1][0][j, None, :] & top
        if all(np.diff(runs(m[j])).max() < n * 0.15 for m, _ in data):
            fixed[j] = np.where(hull, np.minimum(b, 3), -3)
        else:
            fixed[j] = np.where(hull, np.maximum(a[j], np.minimum(b, 3)), a[j])
    a += nd.gaussian_filter(fixed - a, 0.85)
    extend_tip(field, data, top)
    if info.get("fragmented"):
        # Discard only small secondary components of the proposal. The
        # caller still validates every silhouette after mesh extraction.
        labels, count = nd.label(field > 0)
        if count > 1:
            sizes = np.bincount(labels.ravel())[1:]
            fraction = float(1 - sizes.max() / sizes.sum())
            if fraction < 0.01:
                field[(labels != 0) & (labels != sizes.argmax() + 1)] = -1
                info["removed_fraction"] = fraction


def extend_tip(field, data, top):
    """Fill a truncated extremity only along jointly supported rays."""
    n = len(field)
    for sign in [1, -1]:
        volume = field[:, :, ::sign]
        active = volume.max(axis=(0, 1)) > 0
        side = data[1][0][:, ::sign]
        roof = top[:, ::sign]
        available = np.flatnonzero(roof.any(0) & side.any(0))
        if not active.any() or not len(available):
            continue
        end = np.where(active)[0][-1]
        limit = available[-1]
        if limit - end < n * 0.02:
            continue
        if limit - end > n * 0.1 or end < int(n * 0.1):
            continue
        prev = None
        x, y = np.ogrid[:n, :n]
        for i in range(limit, end - int(n * 0.07), -1):
            u, v = np.flatnonzero(roof[:, i]), np.flatnonzero(side[:, i])
            if (
                not len(u)
                or not len(v)
                or (prev is None and max(len(u), len(v)) > n * 0.12)
            ):
                break
            width = min(u[-1] - u[0] + 1, 0.066 * n)
            height = min(v[-1] - v[0] + 1, 0.075 * n)
            if prev is None:
                cx, cy = u.mean(), v.mean()
            else:
                cx = np.clip(prev[0], u[0] + (width - 1) / 2, u[-1] - (width - 1) / 2)
                cy = np.clip(prev[1], v[0] + (height - 1) / 2, v[-1] - (height - 1) / 2)
            prev = cx, cy
            mask = roof[:, i, None] & side[None, :, i] & data[0][0].T
            value = (
                (1 - np.hypot((x - cx) * 2 / width, (y - cy) * 2 / height))
                * min(width, height)
                / 2
            )
            piece = volume[:, :, i]
            overlap = (piece > 0) & (value > 0)
            if overlap.sum() > 0.85 * (value > 0).sum():
                break
            piece[mask] = np.maximum(piece[mask], np.minimum(3, value[mask]))
        if prev is None:
            continue
        region = volume[:, :, end - int(n * 0.08) :]
        region[:] = nd.gaussian_filter(region, 1.2)

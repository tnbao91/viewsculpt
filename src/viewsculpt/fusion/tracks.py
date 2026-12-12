"""Fit visible branch tips in two projections, pairing them with overhead depth."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares, linear_sum_assignment
from skimage.measure import marching_cubes

from ..geometry.volume import signed


def runs(row):
    return np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)


def tips(m):
    seed = []
    for y, row in enumerate(m):
        if y == 0:
            continue
        for a, b in runs(row):
            if m[y - 1, max(0, a - 1) : b + 1].any():
                continue
            centers = []
            prev = (a, b)
            for j in range(y, len(m)):
                cand = [
                    (lo, hi) for lo, hi in runs(m[j]) if lo < prev[1] and hi > prev[0]
                ]
                if len(cand) != 1:
                    break
                lo, hi = cand[0]
                if j > y + 2 and hi - lo > 1.4 * (prev[1] - prev[0]):
                    break
                centers.append(((hi + lo - 1) / 2, (hi - lo) / 2))
                prev = lo, hi
            if len(centers) < len(m) * 0.055:
                continue
            cx, w = np.array(centers).T
            radius = np.percentile(w, 60)
            sel = np.arange(len(w)) > radius * 0.7
            if sel.sum() < 4:
                continue
            slope = np.polyfit(np.arange(len(w))[sel], cx[sel], 1)[0]
            seed.append((y - 0.5, (a + b - 1) / 2, radius / np.hypot(1, slope), slope))
    return np.asarray(seed).reshape(-1, 4)


def ellipse(m):
    n = len(m)
    ys = np.where(m.any(1))[0]
    hi = ys[-1] + 0.5
    i = ys[-int(0.26 * len(ys)) :]
    widths = (n - np.argmax(m[i], 1) - np.argmax(m[i, ::-1], 1)) * 0.5
    center = np.median(np.argmax(m[i], 1) + widths - 0.5)

    def residual(x):
        return widths - x[0] * np.sqrt(
            np.clip(1 - ((i - hi - x[2] + x[1]) / x[1]) ** 2, 0, 1)
        )

    res = least_squares(
        residual,
        [max(widths), len(i) * 0.8, 0],
        bounds=([2, len(i) / 2, -0.55], [n, n, 0.55]),
        loss="soft_l1",
    )
    w, h, off = res.x
    return center, hi + off - h, w, h, np.mean(abs(res.fun))


def base_profile(m):
    ys = np.flatnonzero(m.any(1))
    if len(ys) < max(20, len(m) // 3):
        raise ValueError("Insufficient vertical extent")
    bottom = ys[-1]
    widths = m.sum(1)
    if widths[bottom] > 0.6 * widths.max():
        # A broad, flat foot. Use the abrupt step into the common base.
        step = np.diff(widths.astype(float), prepend=0)
        start = ys[-max(1, len(ys) // 2)]
        first = start + np.argmax(step[start:bottom])
        if step[first] < len(m) * 0.08 or bottom - first < 5:
            raise ValueError("Ambiguous base boundary")
        band = m[first : bottom + 1]
        w = np.median(band.sum(1)) / 2
        center = np.median(np.argmax(band, 1) + band.sum(1) * 0.5 - 0.5)
        bevel = max(1, w - widths[bottom] * 0.5)
        return (center, (bottom + first) / 2, w, (bottom - first + 1) / 2, bevel), True
    model = ellipse(m)
    if model[-1] > max(1.5, len(m) * 0.016):
        raise ValueError("Base profile is not sufficiently constrained")
    return model, False


def score_map(par, y, x, tip):
    result = -np.inf
    for (cx, r, s, t, bend), start in zip(par.reshape(-1, 5), tip, strict=True):
        dy = y - start - r
        dx = x - cx
        h = np.maximum(0, (dy + dx * s) / (1 + s * s))
        for _ in range(2):
            grad = s + 2 * bend * h
            h = np.maximum(
                0, h + ((dx - h * (s + bend * h)) * grad + dy - h) / (1 + grad * grad)
            )
        result = np.maximum(
            result, r + t * h - np.hypot(dx - h * (s + bend * h), dy - h)
        )
    return result


def fit(m, start, stop):
    target = signed(m[:stop])
    y, x = np.where(abs(target) < 3)
    z = target[y, x]
    n = len(m)
    init = np.column_stack((start[:, 1:], np.zeros((len(start), 2))))
    span = np.array([3, 5, 0.7, 0.04, 1.6 / n])
    weights = np.tile([1, 1, 2, 80, 3 * n], len(start))

    def residual(p):
        return np.r_[
            np.clip(score_map(p, y, x, start[:, 0]), -8, 8) - z,
            (p - init.flatten()) * weights,
        ]

    lower = init - span
    lower[:, 1] = np.maximum(lower[:, 1], 1.5)
    if np.any(init[:, 1] <= 1.5):
        raise ValueError("Tip too small")

    def optimize(seed, curved):
        # Start straight. Only allow bending when the silhouette benefits.
        lo, hi = lower.copy(), init + span
        if not curved:
            lo[:, 4], hi[:, 4] = -1e-10, 1e-10
        sol = least_squares(
            residual,
            seed.flatten(),
            bounds=(lo.flatten(), hi.flatten()),
            loss="soft_l1",
            max_nfev=35,
        )
        return sol.x.reshape(-1, 5), float(np.mean(abs(sol.fun[: len(x)])))

    p, err = optimize(init, False)
    p[:, 4] = 0
    if err > 0.45:
        q, best = optimize(p, True)
        if best < err * 0.8:
            p, err = q, best
    if err > 1.5:
        raise ValueError("Insufficient silhouette agreement")
    return np.column_stack([start[:, 0], p]), err


def pair(a, b, top):
    """Match vertical onset and radius. Resolve ties by depth at the top pixel."""
    if len(a) != len(b):
        raise ValueError("Unmatched branch tips")
    n = len(top.mask)
    x = np.rint(a[:, 1]).astype(int)
    z = np.rint(b[:, 1]).astype(int)
    if min(x.min(), z.min()) < 0 or max(x.max(), z.max()) >= n:
        raise ValueError("Clipped tip")
    d = top.depth[np.ix_(z, x)].T.astype(float)
    heights = abs(a[:, 0, None] - b[:, 0])
    cost = heights * 5 + abs(a[:, 2, None] - b[:, 2]) - d
    cost[(heights > max(2, n * 0.025)) | ~top.mask[np.ix_(z, x)].T] = np.inf
    i, j = linear_sum_assignment(cost)
    return a[i], b[j]


def complete_tips(seeds, top):
    """Use a distinct overhead peak for each onset visible in either elevation."""
    n = len(top.mask)
    groups = []
    for y, axis, row in sorted(
        ((r[0], i, r) for i, seed in enumerate(seeds) for r in seed), key=lambda x: x[0]
    ):
        if not groups or y - groups[-1][0] > max(2, 0.025 * n):
            groups.append((y, {}))
        if axis in groups[-1][1]:
            raise ValueError("Ambiguous simultaneous onsets")
        groups[-1][1][axis] = row
    if len(groups) > 8 or all(len(g) == 2 for _, g in groups):
        raise ValueError("No complementary branch tips")
    d = top.depth
    if not top.mask.any() or not np.isfinite(d[top.mask]).all():
        raise ValueError("Invalid overhead depth")
    d = nd.gaussian_filter(
        np.where(top.mask, d, d[top.mask].min()).astype(float), n * 0.01
    )
    peaks = top.mask & (d == nd.maximum_filter(d, 2 * max(2, round(n * 0.04)) + 1))
    points = np.argwhere(peaks)[:, ::-1]
    if not len(groups) <= len(points) <= 32:
        raise ValueError("Indistinct overhead peaks")
    cost = []
    for _, g in groups:
        delta = sum(((points[:, i] - r[1]) / r[2]) ** 2 for i, r in g.items())
        cost.append(np.where(delta <= 0.49, delta, np.inf))
    _, idx = linear_sum_assignment(cost)
    result = [[], []]
    for (y, g), pt in zip(groups, points[idx], strict=True):
        for i, seed in enumerate(seeds):
            if i in g:
                result[i].append(g[i].copy())
            else:
                near = seed[np.argmin(abs(seed[:, 1] - pt[i]))]
                if abs(near[1] - pt[i]) > 2 * near[2]:
                    raise ValueError("Missing tip outside occlusion")
                result[i].append(np.array([y, pt[i], g[1 - i][2], near[3]]))
    # Merged silhouettes can overestimate the width of the visible tip.
    result = np.asarray(result)
    result[:, :, 2] = np.minimum(result[:, :, 2], np.median(result[:, :, 2]))
    return result


def drift(mask, center, height):
    """Fit lateral motion of the base center using the less occluded lower arc."""
    rows = np.flatnonzero(mask.any(1))
    rows = rows[rows > center - 0.22 * height]
    if len(rows) < 6:
        return None
    lo = np.argmax(mask[rows], axis=1) - 0.5
    hi = len(mask) - 0.5 - np.argmax(mask[rows, ::-1], axis=1)
    y = (rows - center) / height
    mid = (hi + lo) / 2
    slope, offset = np.polyfit(y, mid, 1)
    radius = np.median((hi - lo) * 0.5 / np.sqrt(np.maximum(1 - y * y, 0.01)))
    if radius < 2 or np.median(abs(mid - offset - slope * y)) > 1.5:
        return None
    return slope, offset, radius


def solve(views):
    vs = {v.name: v for v in views}
    top = vs["top"]
    masks = [
        vs["front"].mask & vs["back"].mask[:, ::-1],
        vs["left"].mask & vs["right"].mask[:, ::-1],
    ]
    n = len(top.mask)
    profiles = [base_profile(m) for m in masks]
    (one, flat), (two, other) = profiles
    if flat != other or abs(one[1] - two[1]) + abs(one[3] - two[3]) > 0.05 * n:
        raise ValueError("Base projections disagree")
    seeds, stops = [], []
    for m, base in zip(masks, (one, two), strict=True):
        stop = int(round(base[1] - base[3] + 0.5))
        seed = tips(m)
        if not len(seed):
            raise ValueError("No distinct tips")
        seed = seed[seed[:, 0] < stop - 0.12 * n]
        if not 2 <= len(seed) <= 8:
            raise ValueError("Ambiguous tip count")
        seeds.append(seed)
        stops.append(stop)

    def match(initial):
        fitted = [
            fit(m, seed, stop)
            for m, seed, stop in zip(masks, initial, stops, strict=True)
        ]
        a, b = pair(fitted[0][0], fitted[1][0], top)
        return a, b, [e for _, e in fitted]

    try:
        a, b, errors = match(seeds)
    except ValueError:
        a, b, errors = match(complete_tips(seeds, top))
        if max(errors) > 0.6 or np.max(abs(a[:, 2] - b[:, 2])) > n * 0.02:
            raise ValueError("Weak support for occluded tips")
    (mx, _, rx, *_), (mz, _, rz, *_) = one, two
    shift = None
    if not flat:
        cy = (one[1] + two[1]) / 2
        h = (one[3] + two[3]) / 2
        dx, dz = (drift(mask, cy, h) for mask in masks)
        if dx and dz and max(abs(dx[0]), abs(dz[0])) > max(1.5, n * 0.012):
            sx, mx, wx = dx
            sz, mz, wz = dz
            # Overhead projection includes both the section radius and its drift.
            rx, rz = np.hypot(wx, sx), np.hypot(wz, sz)
            shift = (dx, dz)
    im = top.mask.T
    u = (np.arange(n) - mx) / rx
    ok = (abs(u) < 0.98) & im.any(1)
    low = np.argmax(im, 1)[ok] - 0.5
    high = n - 0.5 - np.argmax(im[:, ::-1], 1)[ok]
    u = u[ok]

    def residual(p):
        v = mz + p[0] * rz * u
        delta = rz * np.sqrt((1 - p[0] ** 2) * (1 - u**2))
        return np.r_[v - delta - low, v + delta - high]

    rho = (
        0
        if flat
        else float(
            least_squares(
                residual, [0], bounds=(-0.8, 0.8), loss="cauchy", f_scale=1
            ).x[0]
        )
    )
    if shift:
        rho = (rho * rx * rz - sx * sz) / (wx * wz)
        if abs(rho) >= 0.95:
            raise ValueError("Inconsistent tilted base projections")
    return a, b, (one, two), rho, flat, errors, shift


def shape(n, sol):
    a, b, base, rho, flat, _, shift = sol
    (mx, my, rx, ry, w), (mz, hy, rz, hr, v) = base
    my = (my + hy) / 2
    ry = (ry + hr) / 2
    x, y, z = (
        np.arange(n, dtype="f").reshape([-1 if j == i else 1 for j in range(3)])
        for i in range(3)
    )
    if flat:
        bevel = min(ry, rx, rz, (w + v) / 2)
        field = bevel - np.sqrt(
            np.maximum(0, abs(x - mx) - rx + bevel) ** 2
            + np.maximum(0, abs(y - my) - ry + bevel) ** 2
            + np.maximum(0, abs(z - mz) - rz + bevel) ** 2
        )
    elif shift:
        (sx, mx, rx), (sz, mz, rz) = shift
        height = (y - my) / ry
        u = (x - mx - sx * height) / rx
        w = (z - mz - sz * height) / rz
        field = (
            1 - np.sqrt(height**2 + u**2 + (w - rho * u) ** 2 / (1 - rho * rho))
        ) * ry
    else:
        field = (
            1
            - np.sqrt(
                ((x - mx) / rx) ** 2
                + ((y - my) / ry) ** 2
                + (((z - mz) / rz - rho * (x - mx) / rx) ** 2 / (1 - rho * rho))
            )
        ) * ry
    for (ty, cx, r, s, t, k), (ty2, cz, r2, s2, t2, k2) in zip(a, b, strict=True):
        rad = (r + r2) / 2
        slope = (t + t2) / 2
        cy = (ty + ty2) / 2 + rad
        if cy >= my or rad + slope * (my - cy) < 1:
            raise ValueError("Invalid branch extent")
        # Limit temporary storage to a slab of rows when tracing the swept ball.
        for start in range(0, n, 32):
            block = slice(start, start + 32)
            dx, dy, dz = x - cx, y[:, block] - cy, z - cz
            h = np.clip((dy + s * dx + s2 * dz) / (1 + s * s + s2 * s2), 0, my - cy)
            if k or k2:
                for _ in range(3):
                    gx, gz = s + 2 * k * h, s2 + 2 * k2 * h
                    h = np.clip(
                        h
                        + (
                            (dx - h * (s + k * h)) * gx
                            + (dz - h * (s2 + k2 * h)) * gz
                            + dy
                            - h
                        )
                        / (1 + gx * gx + gz * gz),
                        0,
                        my - cy,
                    )
            diff = (
                rad
                + slope * h
                - np.sqrt(
                    (dx - h * (s + k * h)) ** 2
                    + (dy - h) ** 2
                    + (dz - h * (s2 + k2 * h)) ** 2
                )
            )
            np.maximum(field[:, block], diff, out=field[:, block])
    return nd.gaussian_filter(np.clip(field, -5, 5), 1.15)


def construct_tracks(views, n):
    sol = solve(views)
    from ..geometry.volume import lifted

    a = shape(n, sol)
    solid = a[:, ::-1, :] > 0
    overlaps = {}
    for v in views:
        axis = int(abs(v.R[2]).argmax())
        observed = lifted(v.mask, v.R).squeeze(axis=axis)
        projected = solid.any(axis)
        overlaps[v.name] = float(
            (projected & observed).sum() / (projected | observed).sum()
        )
    if min(overlaps.values()) < 0.85:
        raise ValueError("Track projections disagree with silhouettes")
    del solid
    if any((a.take([0, -1], axis=i) >= 0).any() for i in range(3)):
        raise ValueError("Clipped swept volume")
    # Keep crossings away from grid vertices to avoid degenerate triangles.
    a = np.copysign(np.maximum(np.abs(a), 0.002), a)
    v, f, *_ = marching_cubes(a[:, ::-1, :], 0, allow_degenerate=False)
    v = v.astype(float) - (n - 1) / 2
    i, j, k = v[f.T]
    if (i * np.cross(j, k)).sum() < 0:
        f = f[:, ::-1].copy()
    return (
        v,
        f.astype(np.int32),
        dict(
            projection_iou=overlaps,
            base_drift=sol[6],
            front=sol[0].tolist(),
            side=sol[1].tolist(),
            flat=sol[4],
            errors=sol[5],
        ),
    )

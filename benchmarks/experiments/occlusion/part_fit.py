"""Find protruding ellipsoids in orthographic clay renders."""

import numpy as np
from lamp import at
from scipy import ndimage as nd
from scipy.optimize import least_squares, minimize
from scipy.signal import fftconvolve
from scipy.special import expit

from viewsculpt.images import unit


def shade(x, y, r, light):
    a, b, c = r
    t = 1 - (x / a) ** 2 - (y / b) ** 2
    z = np.sqrt(np.maximum(t, 0))
    n = unit(np.stack([x / a**2, y / b**2, z / c], axis=-1))
    return np.maximum(*[n @ g[:3] + g[3] for g in light]), t


def detect(gray, mask, light):
    size = len(mask)
    distance = nd.distance_transform_edt(mask)
    best = []
    for a in np.geomspace(size * 0.021, size * 0.076, 11):
        for ratio in [0.58, 0.8, 1.0, 1.25]:
            b = a * ratio
            u, v = int(np.ceil(a)), int(np.ceil(b))
            y, x = np.mgrid[-v : v + 1, -u : u + 1]
            for ratio_z in [0.66, 1.0]:
                c = np.sqrt(a * b) * ratio_z
                target, t = shade(x, -y, (a, b, c), light)
                weight = (t > 0.03).astype(float)
                weight /= weight.sum()

                def corr(img, w):
                    return fftconvolve(img, w[::-1, ::-1], mode="same")

                err = (
                    corr(gray**2, weight)
                    - 2 * corr(gray, target * weight)
                    + (weight * target**2).sum()
                )
                err[distance < min(a, b) * 0.95] = 1e9
                for j, i in np.argwhere(
                    (nd.minimum_filter(err, 5) == err) & (err < 32**2)
                ):
                    best.append((np.sqrt(max(0, err[j, i])), i, j, a, b, c))
    peaks = []
    for p in sorted(best):
        if all(
            ((p[1] - x) / a) ** 2 + ((p[2] - y) / b) ** 2 > 1.5
            for _, x, y, a, b, c in peaks
        ):
            peaks.append(p)
    return np.array(peaks)


def dome(x, y, p, light):
    u, v, a, b, c, hx, hy = p
    X, Y = (x - u) / a, (v - y) / b
    r2 = X * X + Y * Y
    Z = np.sqrt(np.maximum(1 - r2, 0.0001))
    normals = unit(np.stack([(c * X - Z * hx) / a, (c * Y - Z * hy) / b, Z], axis=-1))
    lit, dark = light
    brightness = np.maximum(normals @ lit[:3] + lit[3], normals @ dark[:3] + dark[3])
    return r2, brightness, c * Z + hx * X + hy * Y


def fit(gray, peak, light):
    _, u, v, a, b, c = peak
    y, x = np.mgrid[-20:21, -20:21]
    idx = np.hypot(x, y) < 1.8 * max(a, b) + 2
    y = np.clip(y[idx] + int(v), 0, len(gray) - 1)
    x = np.clip(x[idx] + int(u), 0, len(gray) - 1)
    image = gray[y, x]

    def fun(p):
        r2, brightness, _ = dome(x, y, p, light)
        # Accumulate robust support on the interior of the ellipse.
        diff = (brightness - image) / noise
        valid = 1 / (1 + np.exp(np.clip((r2 - 0.965) * 36, -50, 50)))
        return np.sqrt(1 + valid * (2.1 * (1 - 1 / np.sqrt(1 + diff**2)) - 1))

    out = []
    for k, noise in [(1.0, 16), (1.32, 16), (1.0, 7)]:
        p = np.array([u, v, a * k, b * k, c * k, 0.0, 0.0])
        z = least_squares(
            fun,
            p,
            bounds=(
                [u - a, v - b, a * 0.65, b * 0.65, c * 0.5, -a, -b],
                [u + a, v + b, a * 1.85, b * 1.85, c * 2, a, b],
            ),
            max_nfev=32,
        )
        p = z.x
        r2, brightness, _ = dome(x, y, p, light)
        err = np.abs(brightness - image)[r2 < 0.95]
        support = len(x) - 2 * z.cost
        out.append((support, p, np.median(err), np.mean(err < 12)))
    return max(out, key=lambda a: (a[2] < 3 and a[3] > 0.76, a[0]))


def plausible(p, size):
    return max(p[2:4]) < size * 0.081 and np.hypot(*(p[5:7] / p[2:4])) <= 0.8


def parts(view, light):
    gray = view.rgb.mean(2)
    results = []
    for peak in detect(gray, view.mask, light):
        if peak[0] > 21:
            break
        s, p, err, good = fit(gray, peak, light)
        if not (s > 36 and err < 3 and good > 0.76):
            continue
        if not plausible(p, len(gray)):
            continue
        results.append(p)
    return results


def shape(p, z, size):
    u, v, a, b, c, h, k = p
    mid = (size - 1) / 2
    A = np.array([[a, 0, 0], [0, b, 0], [h, k, c]])
    return np.array([u - mid, mid - v, z]), A @ A.T


def project(center, Q, R, size):
    mid = (size - 1) / 2
    x, y, z = R @ center
    S = R @ Q @ R.T
    return (x + mid, mid - y, z), S


def draw(x, y, origin, S, light):
    u, v, z = origin
    T = np.linalg.inv(S)
    X = x - u
    Y = v - y
    h = -(T[2, 0] * X + T[2, 1] * Y) / T[2, 2]
    t = 1 - (T[0, 0] * X * X + 2 * T[0, 1] * X * Y + T[1, 1] * Y * Y - T[2, 2] * h * h)
    Z = h + np.sqrt(np.maximum(0, t) / T[2, 2])
    n = unit(np.stack([X, Y, Z], axis=-1) @ T)
    brightness = np.maximum(*[n @ g[:3] + g[3] for g in light])
    return t, Z + z, brightness


def depth(p, views, renders, light):
    size = len(views[0].mask)
    y, x = np.indices((size, size))
    t, _, dz = dome(x, y, p, at(light, views[0].name))
    ok = (t < 0.77) & np.isfinite(renders[0])
    if ok.sum() < 10:
        return None
    z0 = np.median((renders[0] - dz)[ok])

    def scores(v, buf):
        (u, w, _), S = project(*shape(p, z0, size), v.R, size)
        select = (abs(x - u) < np.sqrt(S[0, 0]) + 10) & (
            abs(y - w) < np.sqrt(S[1, 1]) + 10
        )
        X, Y = x[select], y[select]
        gray = v.rgb.mean(2)[select]
        mask = v.mask[select]
        ref = buf[select]
        result = []
        for z in grid:
            origin, S = project(*shape(p, z, size), v.R, size)
            t, d, brightness = draw(X, Y, origin, S, at(light, v.name))
            visible = (t > 0.015) & (d > ref - 1.5)
            diff = abs(gray - brightness)
            score = np.where(mask, 1.8 / (1 + (diff / 15) ** 2) - 0.8, -1.5)
            result.append((score[visible].sum(), visible.sum()))
        return np.array(result)

    grid = z0 + np.arange(-6, 6.01, 0.125)
    data = np.stack([scores(v, b) for v, b in zip(views[1:], renders[1:])])
    overall = data[:, :, 0].sum(0) - 0.45 * (grid - z0) ** 2
    ix = np.argmax(overall)
    return z0, grid[ix], data[:, ix, :], grid, overall


def refine(p, z, views, renders, light):
    size = len(views[0].mask)
    y, x = np.indices((size, size))
    items = []
    for v, buf in zip(views, renders):
        (u, w, d), S = project(*shape(p, z, size), v.R, size)
        select = (abs(x - u) < np.sqrt(S[0, 0]) + 5) & (
            abs(y - w) < np.sqrt(S[1, 1]) + 5
        )
        items.append(
            (
                v.R,
                x[select],
                y[select],
                v.rgb.mean(2)[select],
                v.mask[select],
                buf[select],
            )
        )

    def fun(par):
        center, Q = shape(par[:7], par[7], size)
        total = 0.0
        for v, (R, X, Y, image, mask, ref) in zip(views, items, strict=True):
            origin, S = project(center, Q, R, size)
            t, d, brightness = draw(X, Y, origin, S, at(light, v.name))
            score = np.where(
                mask, 1.9 / (1 + ((image - brightness) / 9) ** 2) - 0.9, -1.8
            )
            total += np.sum(
                score * expit(52 * (t - 0.025)) * expit((d - ref + 1.6) * 3)
            )
        return -total + 0.6 * np.sum((par - start) ** 2)

    start = np.r_[p, z]
    limit = np.minimum(
        [1.8, 1.8, 1.8, 1.8, 2, 1.8, 1.8, 2.5],
        np.r_[2.0, 2.0, p[2:5] * 0.45, 2.0, 2.0, 3.0],
    )
    out = minimize(
        fun,
        start,
        method="Powell",
        bounds=list(zip(start - limit, start + limit)),
        options={"maxiter": 8, "xtol": 0.025},
    )
    return out.x if out.fun < fun(start) else start


def nested(parent, view, light):
    """Propose small raised details only for a compact residual inside a fitted cap."""
    from scipy.optimize import differential_evolution

    gray = view.rgb.mean(2)
    y, x = np.indices(gray.shape)
    r2, base, dz = dome(x, y, parent[:7], light)
    keep = r2 < 0.83
    active = keep & (abs(gray - base) > 13)
    if not 7 <= active.sum() <= 0.25 * keep.sum():
        return None
    yy, xx = np.where(active)
    if max(np.std(yy), np.std(xx)) > 1.7:
        # Sparse residuals at the perimeter can obscure a compact raised detail.
        # Keep the full photometric verification below, including all outliers.
        from scipy import ndimage as nd

        labels, _ = nd.label(active, np.ones((3, 3)))
        counts = np.bincount(labels.ravel())[1:]
        if counts.max() < max(7, 0.7 * active.sum()):
            return None
        yy, xx = np.where(labels == 1 + counts.argmax())
        if max(np.std(yy), np.std(xx)) > 1.7:
            return None
    u, v = xx.mean(), yy.mean()
    X, Y = x[keep], y[keep]
    back, z, observed = base[keep], dz[keep], gray[keep]

    def par(q):
        i, j, a, b, c, h, k, offset = q
        p = np.array([i, j, a, b, c, h, k])
        return p, dome(i, j, parent[:7], light)[2] + offset

    def error(q):
        p, origin = par(q)
        t, brightness, front = dome(X, Y, p, light)
        alpha = expit(50 * (1 - t)) * expit(18 * (front + origin - z))
        residual = alpha * (brightness - back) + back - observed
        return (
            np.sum(np.log1p((residual / 7) ** 2))
            + 0.8 * ((p[2] - p[3]) ** 2 + p[5] ** 2 + p[6] ** 2)
            + 0.5 * q[-1] ** 2
        )

    opt = differential_evolution(
        error,
        [
            (u - 1.4, u + 1.4),
            (v - 1.4, v + 1.4),
            (1.3, 3.6),
            (1.3, 3.6),
            (0.7, 2.7),
            (-1, 1),
            (-1, 1),
            (-1.1, 0.35),
        ],
        seed=17,
        popsize=6,
        maxiter=38,
        tol=0.002,
    )
    if opt.fun > 0.45 * np.sum(np.log1p(((observed - back) / 7) ** 2)):
        return None
    p, origin = par(opt.x)
    return np.r_[p, parent[7] + origin]

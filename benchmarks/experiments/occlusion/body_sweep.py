"""Fit a tapered quadratic sweep from three orthographic silhouettes."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares


def path(w, t):
    a, b, c = w[:9].reshape(3, 3)
    t = t[:, None]
    return np.column_stack(
        ((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t**2 * c, w[9] * (1 - t) + w[10] * t)
    )


def solve(views, info):
    masks = {v.name: v.mask for v in views}
    sx, sz = info["sign"], info["zsign"]
    axis, cut = info["axis"], info["cut"]
    y = info["lo"]
    f = masks["front"][:, ::sx]
    s = masks["left"][:, ::sz]
    top = masks["top"][::sz, ::sx]
    if sx < 0:
        axis = 191 - axis
    if sz < 0:
        cut = 191 - cut
    far = np.where(f[y : info["hi"]])[1].max()
    back = np.where(s[y : info["hi"]])[1].min()
    r = (cut - back) * 0.41
    end = np.array([far - r, y + r, back + r])
    root = np.array([axis + r, info["hi"] - r * 0.65, cut + r])
    bulge = root * 0.5 + end * 0.5 + [r * 0.45, r * 0.7, -r * 0.3]
    seed = np.r_[root, bulge, end, r, r]
    pairs = []
    for m, axes in [(f, [0, 1]), (s, [2, 1]), (top, [0, 2])]:
        v, u = np.where(m & ~nd.binary_erosion(m))
        sel = ((u > axis + 2.2 * r) if axes[0] == 0 else (u < cut)) & (
            (v >= y - 2) if axes[1] == 1 else (v < cut)
        )
        if axes == [0, 1]:
            sel &= u > far - 1.35 * r
        pairs.append(
            (axes, np.stack((u[sel], v[sel]), 1), nd.distance_transform_edt(~m))
        )
    phi = np.arange(36) * np.pi / 18
    circle = np.stack((np.cos(phi), np.sin(phi)), 1)

    def residual(w):
        p = path(w, np.linspace(0, 1, 27))
        terms = [(w - seed) / r * 2, [(w[-1] - w[-2]) * 0.6]]
        for axes, points, dist in pairs:
            center = p[:, axes]
            d = np.linalg.norm(points[:, None] - center, axis=2) - p[:, 3]
            err = d.min(1)
            terms.append(4 * np.tanh(err / 4))
            rim = center[:, None] + circle * p[:, None, 3:4]
            terms.append(nd.map_coordinates(dist, rim.T[::-1], order=1).ravel() * 0.65)
        return np.concatenate(terms)

    limits = r * np.array([0.65, 0.8, 0.8, 1, 1, 1, 0.6, 0.6, 0.6, 0.35, 0.35])
    w = least_squares(
        residual, seed, bounds=(seed - limits, seed + limits), max_nfev=45
    ).x
    curve = path(w, np.linspace(0, 1, 80))
    if sx < 0:
        curve[:, 0] = 191 - curve[:, 0]
    if sz < 0:
        curve[:, 2] = 191 - curve[:, 2]
    print("sweep", curve[[0, 39, -1]].round(2), flush=True)
    return curve


def fill(y, x, z, curve):
    out = np.zeros((len(y), x.size, z.size), bool)
    for u, v, w, r in curve:
        sy, sx, sz = [
            np.flatnonzero(abs(a.ravel() - c) <= r) for a, c in [(y, v), (x, u), (z, w)]
        ]
        out[np.ix_(sy, sx, sz)] |= (y[sy] - v) ** 2 + (x[:, sx] - u) ** 2 + (
            z[:, :, sz] - w
        ) ** 2 <= r * r
    return out

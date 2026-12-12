"""Compare paired bevels against rendered rounded steps under fitted light."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from ..mesh import render


@lru_cache(maxsize=1)
def atlas():
    # Render once and reuse the two opposing nine-pixel normal strips.
    fields = []
    pars = []
    x, y, z = np.ogrid[-12:13, -4:5, -5:15]
    for radius in np.arange(1.5, 6.1, 0.5):
        for height in np.arange(2.0, 10.1, 0.5):
            for sigma, circle in [
                (s, c) for s in [0.5, 0.7, 0.85, 1.05] for c in [False, True]
            ]:
                dist = np.hypot(x, y) if circle else abs(x)
                field = np.minimum(
                    z,
                    np.hypot(
                        np.maximum(dist - 7 + radius, 0),
                        np.maximum(z - height + radius, 0),
                    )
                    - radius,
                )
                v, f, *_ = marching_cubes(
                    -np.broadcast_to(gaussian_filter(field, sigma), (25, 9, 20)).copy(),
                    0,
                    allow_degenerate=False,
                )
                v = v - [12, 4, 5]
                if np.cross(*[v[f[:, j]] - v[f[:, 0]] for j in (1, 2)])[:, 2].sum() < 0:
                    f = f[:, ::-1].copy()
                d, n = render(v, f, np.eye(3), 26)
                fields.append(
                    np.stack([n[12, 6 - 3 : 6 + 6], n[12, 19 - 5 : 19 + 4][::-1]])
                )
                pars.append((radius, height, sigma, circle))
    return np.array(pars), np.stack(fields)


def profile(g, part):
    a, b, c, d = part
    if min(a, c, 192 - b, 192 - d) < 10 or min(b - a, d - c) < 7:
        raise ValueError("Insufficient profile support")
    for q, lo, hi, u, v in [(g, a, b, c, d), (g.T, c, d, a, b)]:
        o = (v + u - 1) / 2
        row = np.median(q[abs(np.arange(192) - o) < max(1.5, 0.12 * (v - u))], 0)
        i = hi - 4 + np.argmin(row[hi - 4 : hi + 4])
        j = min(
            range(lo - 4, lo + 4),
            key=lambda k: row[k] - 0.5 * (row[k - 1] + row[k + 1]),
        )
        if i - j < 5 or np.ptp(row[j - 3 : i + 4]) < 25:
            raise ValueError("Weak or overlapping edges")
        yield np.stack([row[j - 3 : j + 6], row[i - 5 : i + 4][::-1]]), j, i


def solve(g, part, lights):
    params, n = atlas()
    dif = []
    X = []
    obs = []

    for axis, (pair, j, i) in enumerate(profile(g, part)):
        xy = n[:, :, :, 0] * ([1, -1][axis])
        nz = n[:, :, :, 2]

        def shade(light):
            return xy * light[axis] + nz * light[2] + light[3]

        end = min(9, (i - j) // 2 + 4)
        active = shade(lights[0]) >= shade(lights[1])
        active[:, 0] = True
        design = np.stack(
            [
                xy * active * (axis == 0),
                xy * active * (axis == 1),
                1 - active * nz,
                (~active) * nz,
            ],
            axis=-1,
        )
        dif.append((pair - nz * active * sum(lights[0][2:]))[:, :, :end])
        X.append(design[:, :, :end].reshape(len(params), -1, 4))
        obs.append((j, i))
    dif = np.hstack([d.reshape(len(params), -1) for d in dif])
    X = np.concatenate(X, axis=1)
    # Fit both axes jointly, regularizing local light toward the global fit.
    prior = np.array([*lights[0][:2], lights[1][-1] - 4, 10])
    weights = np.array([0.4, 0.4, 0.28, 0.24])
    XT = X.transpose(0, 2, 1)
    beta = np.linalg.solve(
        XT @ X + np.diag(weights**2),
        XT @ dif[:, :, None] + (prior * weights**2)[:, None],
    )[:, :, 0]
    residual = dif - (X @ beta[:, :, None])[:, :, 0]
    cost = np.sqrt(
        (np.minimum(residual**2, 400).sum(1) + (((beta - prior) * weights) ** 2).sum(1))
        / dif.shape[1]
    )
    return params, cost, obs

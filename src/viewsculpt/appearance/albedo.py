"""Estimate relative diffuse color under camera-relative illumination."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..mesh import normals, render
from ..refinement.refine import lookup


def observe(v, f, views):
    N = normals(v, f)
    for view in views:
        n = len(view.mask)
        mid = (n - 1) * 0.5
        z, _ = render(v, f, view.R, n, N)
        x, y, d = (v @ view.R.T).T
        uv = [mid - y, mid + x]
        normal = N @ view.R.T
        visibility = lookup(view.mask.astype(float), uv)
        delta = abs(d - lookup(np.where(np.isfinite(z), z, -n), uv))
        w = np.clip(normal[:, 2], 0, 1) ** 2 * visibility * np.clip(1.6 - delta, 0, 1)
        _, ids = nd.distance_transform_edt(~view.mask, return_indices=True)
        rgb = view.rgb[tuple(ids)].astype(float)
        col = np.stack([lookup(c, uv) for c in rgb.transpose(2, 0, 1)], 1)
        yield col, normal, w


def gain(n, p):
    light = np.array([p[0], p[1], 1.0])
    light /= np.linalg.norm(light)
    return p[2] + (1 - p[2]) * np.maximum(0, n @ light)


def estimate(obs, v):
    chunks = []
    for i, (a, na, wa) in enumerate(obs):
        for b, nb, wb in obs[:i]:
            x, y = a.mean(1), b.mean(1)
            ok = (wa > 0.08) & (wb > 0.08) & (x > 12) & (y > 12)
            ix = np.flatnonzero(ok)
            if not len(ix):
                continue
            ix = ix[
                np.linalg.norm(a[ix] / x[ix, None] - b[ix] / y[ix, None], axis=1) < 0.16
            ]
            if len(ix) < 16:
                continue
            cells = np.floor(v[ix] / 8).astype(int)
            test = (cells @ [17, 23, 31]) % 5 == 0
            chunks.append(
                np.c_[
                    na[ix],
                    nb[ix],
                    np.log(x[ix] / y[ix]),
                    (wa[ix] * wb[ix]) ** 0.25,
                    test,
                ]
            )
    if not chunks or sum(map(len, chunks)) < 150:
        raise ValueError("Too few consistent overlaps")
    data = np.concatenate(chunks)
    if len(data) > 8000:
        data = data[np.random.default_rng(0).choice(len(data), 8000, replace=False)]
    a, b, d, w = data[:, :3], data[:, 3:6], data[:, 6], data[:, 7]
    hold = data[:, 8] > 0
    if hold.sum() < 30 or (~hold).sum() < 100:
        raise ValueError("Insufficient independent surface coverage")

    def residual(p):
        return w * (np.log(gain(a, p)) - np.log(gain(b, p)) - d)

    fit = least_squares(
        lambda p: residual(p)[~hold],
        [0, 0, 0.55],
        loss="soft_l1",
        f_scale=0.07,
        bounds=([-4, -4, 0.18], [4, 4, 0.99]),
        max_nfev=35,
    )
    err = np.mean(abs(residual(fit.x)[hold]))
    raw = np.mean(abs((d * w)[hold]))
    return fit.x, dict(
        pairs=len(w),
        held=int(hold.sum()),
        before=float(raw),
        after=float(err),
        light=fit.x.tolist(),
    )


def solve(v, f, views):
    obs = list(observe(v, f, views))
    p, report = estimate(obs, v)
    if (
        report["before"] < 0.045
        or report["after"] > 0.8 * report["before"]
        or not 0.19 < p[2] < 0.87
    ):
        return None, dict(
            **report,
            selected=False,
            reason="Inconclusive lighting on held surface patches",
        )
    report["selected"] = True
    rgb = np.zeros_like(v, dtype=float)
    total = np.zeros(len(v))
    for color, N, w in obs:
        g = gain(N, p)
        weight = w**1.5 * g
        rgb += color * (weight / g)[:, None]
        total += weight
    ok = total > 1e-5
    rgb[ok] /= total[ok, None]
    rgb[~ok] = rgb[ok][cKDTree(v[ok]).query(v[~ok])[1]]
    return np.round(rgb).clip(0, 255).astype("uint8"), report

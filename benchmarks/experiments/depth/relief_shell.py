"""Identify extended convex support surfaces on a reconstructed mesh."""

import numpy as np
from scipy.optimize import least_squares

from viewsculpt.images import unit


def distance(points, p):
    v = (points - p[:3]) / p[3:]
    return (
        (np.sum(v * v, axis=1) - 1)
        * 0.5
        / np.maximum(0.001, np.linalg.norm(v / p[3:], axis=1))
    )


def fit(mesh, start, scale):
    pts = mesh.vertices * 96
    delta = (pts - start[:3]) / start[3:]
    pts = pts[np.linalg.norm(delta, axis=1) < 1.55]
    if len(pts) < 100:
        return
    lo = np.r_[start[:3] - start[3:] * 0.65, start[3:] * 0.48]
    hi = np.r_[start[:3] + start[3:] * 0.65, start[3:] * 1.55]
    p = start
    for width in [scale, scale * 0.46, 0.65]:
        p = least_squares(
            lambda x: distance(pts, x),
            p,
            bounds=(lo, hi),
            loss="cauchy",
            f_scale=width,
            max_nfev=24,
        ).x
    return p


def photo_fit(mesh, views, light, p):
    y, x = np.indices((192, 192))
    data = []
    for view in views:
        a, b, c = view.R @ p[:3]
        r, s, t = abs(view.R) @ p[3:]
        d = mesh.render(view.name, 192)[0]
        u = x - 95.5
        w = 95.5 - y
        h = 1 - ((u - a) / r) ** 2 - ((w - b) / s) ** 2
        z = c + t * np.sqrt(np.maximum(0, h))
        sel = (h > 0.08) & (abs(z - d) < max(2.5, 0.15 * t)) & view.mask
        if sel.sum() < 15:
            continue
        data.append((view.R, u[sel], w[sel], view.rgb.mean(2)[sel], light[view.name]))
    if not data:
        return p

    def cost(q):
        errors = []
        for R, u, w, gray, model in data:
            a, b, c = R @ q[:3]
            r, s, t = abs(R) @ q[3:]
            X, Y = (u - a) / r, (w - b) / s
            Z = np.sqrt(np.maximum(0.001, 1 - X**2 - Y**2))
            n = unit(np.stack([X / r, Y / s, Z / t], 1))
            predicted = np.maximum(*[n @ g[:3] + g[3] for g in model])
            errors.append(predicted - gray)
        return np.r_[np.concatenate(errors), 3 * (q - p)]

    for width in [8, 3]:
        p = least_squares(
            cost, p, bounds=(p - 2, p + 2), loss="cauchy", f_scale=width, max_nfev=15
        ).x
    return p


def seed(q, factor):
    h = max(q[2:4]) * factor
    return np.r_[q[0] - 95.5, 95.5 - q[1], q[7] - h * 0.8, h, h, h * 0.8]


if __name__ == "__main__":
    import json

    from relief_probe import dest, inputs

    mesh, views, lighting = inputs(step="candidate")
    ps = np.array(json.loads((dest / "side/cub/peaks.json").read_text()))
    for q, factors in [
        (ps[:2].mean(0), [5, 6, 7, 8]),
        (ps[2], [1.5, 1.8, 2, 2.25, 2.5]),
    ]:
        for f in factors:
            s = seed(q, f)
            p = fit(mesh, s, s[3] * 0.08)
            print(
                f, p.round(2), photo_fit(mesh, views, lighting, p).round(2), flush=True
            )


def contours(views, p):
    # Subpixel crossing is constrained by the last interior and first exterior sample.
    observations = []
    for v in views:
        a, b, c = v.R @ p[:3]
        r, s, t = abs(v.R) @ p[3:]
        y, x = np.where(v.mask)
        for axis in (0, 1):
            mask = v.mask if axis == 0 else v.mask.T
            row, col = np.where(np.diff(mask.astype(int), axis=1) != 0)
            u, w = (col - 95.0, 95.5 - row) if axis == 0 else (row - 95.5, 95.0 - col)
            h, k = (u - a) / r, (w - b) / s
            sel = (abs(np.hypot(h, k) - 1) * min(r, s) < 1.8) & (
                abs(h if axis == 0 else k) > 0.6
            )
            if sel.any():
                observations.append((v.R, u[sel], w[sel], axis))
    if not observations:
        return p

    def cost(q):
        errors = [(q - p) * 1.6]
        for R, x, y, axis in observations:
            a, b, c = R @ q[:3]
            r, s, t = abs(R) @ q[3:]
            h, k = (x - a) / r, (y - b) / s
            if axis == 0:
                errors.append(abs(x - a) - r * np.sqrt(np.maximum(0.001, 1 - k * k)))
            else:
                errors.append(abs(y - b) - s * np.sqrt(np.maximum(0.001, 1 - h * h)))
        return np.concatenate(errors)

    return least_squares(
        cost, p, bounds=(p - 0.95, p + 0.95), loss="cauchy", f_scale=0.52, max_nfev=20
    ).x

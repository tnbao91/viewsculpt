"""Confirm bilateral convex features on opposing lateral images."""

import numpy as np
from lamp import at, lights
from part_fit import detect, draw, fit, project, shape
from scipy.optimize import minimize
from scipy.special import expit


def estimates(src, views):
    light = lights(src, views)
    by_name = {v.name: v for v in views}
    if not {"left", "right"} <= set(by_name):
        return
    left, right = by_name["left"], by_name["right"]
    n = len(left.mask)
    peaks = []
    for view in [left, right]:
        gray = view.rgb.mean(2)
        candidates = detect(gray, view.mask, at(light, view.name))
        peaks.append([p for p in candidates if p[0] < 12 and min(p[3:5]) > n * 0.03])
    for p in peaks[0]:
        for q in peaks[1]:
            if abs(p[1] + q[1] - n + 1) > 2.5 or abs(p[2] - q[2]) > 2.5:
                continue
            if np.max(abs(p[3:5] - q[3:5])) > 2.5:
                continue
            pair = []
            for peak, v in [(p, left), (q, right)]:
                gray = v.rgb.mean(2)
                _, par, err, good = fit(gray, peak, at(light, v.name))
                u, w, a, b, c, h, k = par
                if err > 6 or good < 0.6:
                    break
                y, x = np.indices((n, n))
                X = (x - u) / a
                Y = (w - y) / b
                Z = 1 - X**2 - Y**2
                d = src.render(v.name, n)[0]
                valid = (Z > 0.3) & np.isfinite(d)
                if valid.sum() < 50:
                    break
                depth = np.median(
                    (d - X * h - Y * k - np.sqrt(np.maximum(0, Z)) * c)[valid]
                )
                pair.append(np.r_[par, depth])
            if len(pair) == 2:
                yield np.array(pair)


def fit_pair(src, views, pair):
    size = len(views[0].mask)
    light = lights(src, views)
    mid = (size - 1) / 2
    p, q = pair
    q = q.copy()
    q[0] = 2 * mid - q[0]
    q[5] *= -1
    start = np.r_[0.5 * (p[:7] + q[:7]), p[7], q[7], 0.0]

    def geometry(w):
        for sign, d in [(-1, w[7]), (1, w[8])]:
            center, Q = shape(w[:7], d, size)
            T = np.array([[0, 0, sign], [0, 1, 0], [1, 0, 0]], float)
            Q[0, 1] = Q[1, 0] = w[9] * w[2] * w[3]
            yield T @ center, T @ Q @ T.T

    obs = []
    y, x = np.indices((size, size))
    for v in views:
        z = src.render(v.name, size)[0]
        for j, (c, Q) in enumerate(geometry(start)):
            if v.name in ("left", "right") and (v.name == "left") != (j == 0):
                continue
            (u, w, d), S = project(c, Q, v.R, size)
            sel = (abs(x - u) < np.sqrt(S[0, 0]) + 7) & (
                abs(y - w) < np.sqrt(S[1, 1]) + 7
            )
            obs.append(
                (
                    j,
                    v.R,
                    x[sel],
                    y[sel],
                    v.rgb.mean(2)[sel],
                    v.mask[sel],
                    z[sel],
                    v.name,
                )
            )

    def loss(w, detail=False):
        geo = list(geometry(w))
        scores = []
        for j, R, X, Y, image, mask, ref, name in obs:
            origin, S = project(*geo[j], R, size)
            t, d, brightness = draw(X, Y, origin, S, at(light, name))
            visible = expit(68 * (t - 0.01)) * expit(2 * (d - ref + 1.65))
            e = abs(image - brightness)
            score = np.where(mask, 1.85 / (1 + (e / 10) ** 2) - 0.85, -2)
            total = np.sum(score * visible)
            good = (visible > 0.55) & mask
            scores.append(
                (
                    name,
                    round(total, 2),
                    int(good.sum()),
                    round(np.median(e[good]), 2) if good.any() else None,
                )
            )
        if detail:
            return scores
        return -sum(s[1] for s in scores) + 0.35 * np.sum((w - start) ** 2)

    limits = np.r_[3, 4, 4, 4, 4, 4, 4, 6, 6, 0.24]
    bounds = list(zip(start - limits, start + limits))
    out = minimize(
        loss,
        start,
        method="Powell",
        bounds=bounds,
        options=dict(maxiter=12, xtol=0.005),
    )
    return out.x, list(geometry(out.x)), loss(out.x, True)


if __name__ == "__main__":
    from body_probe import inputs

    src, views = inputs()
    for ps in estimates(src, views):
        print("seed", ps.round(2), flush=True)
        p, geo, quality = fit_pair(src, views, ps)
        print(
            "fit",
            p.round(2),
            [(c.round(2), np.linalg.eigvalsh(Q) ** 0.5) for c, Q in geo],
            quality,
            flush=True,
        )

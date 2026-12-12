"""Refine cavity depth and interpolation lengths under shared lighting."""

import numpy as np
from scipy.optimize import least_squares


def refine(vs, params, initial, lathe):
    size = len(vs[0].mask)
    lo, hi, b, a = params
    slope = (a - b) / (hi - lo)
    q = initial["depth"]
    width = initial["width"]
    span = slope * q - initial["shift"]
    outer = initial.get("outer", [])
    if not (
        5 <= q <= hi - lo - 1 and 0.01 <= span < a * 0.7 and width + span < a - 0.5
    ):
        return
    if len(outer) == 2 and outer[1] - outer[0] < 0.021:
        return
    top = next(v for v in vs if v.name == "top")
    y, x = np.where(top.mask)
    hold = (x // 11 + 2 * (y // 11)) % 4 == 0
    target = top.rgb[y, x].mean(1)
    front = next(v for v in vs if v.name == "front")
    fy, fx = np.where(front.mask)
    fy, fx = fy[::3], fx[::3]
    hold = np.r_[hold, (fx // 11 + 2 * (fy // 11)) % 4 == 0]
    target = np.r_[target, front.rgb[fy, fx].mean(1)]
    floor = np.percentile(target[~hold], 2)

    def model(v):
        d, w, r, i, j = v[:5]
        rings = (i,) if j < 0.02 else (i, i + (1 - i) * j)
        return lathe(params, w, d, size, d * slope - r, outer=tuple(v[5:]), inner=rings)

    def error(m, save=None):
        n = m.render("top", size)[1][y, x]
        n = np.vstack([n, m.render("front", size)[1][fy, fx]])
        mat = np.c_[n, np.ones(len(n))]
        keep = ~hold
        for _ in range(4):
            g = np.linalg.lstsq(mat[keep], target[keep], rcond=None)[0]
            pred = mat @ g
            keep = (pred > floor) & ~hold
        if save is not None:
            save.update(light=g.tolist(), light_z=float(g[2]), ambient=float(floor))
        return np.maximum(pred, floor) - target

    def residual(v, save=None):
        return error(model(v), save)

    # Both candidates must compete on the same training and held-out pixels.
    base = lathe(
        params,
        width,
        q,
        size,
        initial["shift"],
        outer=outer,
        inner=initial.get("inner", ()),
    )
    original = np.abs(error(base))
    baseline = original[~hold].mean()
    held = original[hold].mean()

    def fun(v):
        d, w, r, i, j = v[:5]
        return np.r_[
            residual(v)[~hold],
            500 * max(0, d * slope - r - w + 0.75),
            500 * max(0, w + r - a + 1),
        ]

    results = []
    for d in [q, hi - lo - 3]:
        for i, j in [(0.26, 0), (0.18, 0.75)]:
            start = [d, width, span, i, j, *outer]
            middle = (outer[0] + outer[-1]) / 2 if len(outer) == 2 else 0
            lower = [0.01, middle + 0.01] if middle else [0.01] * len(outer)
            upper = [middle - 0.01, 0.99] if middle else [0.99] * len(outer)
            sol = least_squares(
                fun,
                start,
                bounds=(
                    [5, 1, 0.01, 0.02, 0, *lower],
                    [hi - lo - 1, a / 2, a * 0.7, 0.97, 0.98, *upper],
                ),
                diff_step=0.001,
                max_nfev=24,
                loss="soft_l1",
                f_scale=2,
            )
            err = np.abs(residual(sol.x))
            results.append((err[~hold].mean(), err[hold].mean(), sol.x))
    results.sort(key=lambda r: r[0])

    train, check, v = results[0]
    d, w, r, i, j = v[:5]
    if w + r > a - 0.75 or d * slope - r > w - 0.6:
        return
    if (
        abs(d - q) < max(1, 0.015 * (hi - lo))
        and initial["holdout"] < 0.85 * initial["alt_error"]
    ):
        return
    if train > min(1.5, 0.70 * baseline) or check > min(1.5, 0.70 * held):
        return
    if any(
        abs(t[2][0] - d) > 0.08 * (hi - lo) and t[1] < 1.25 * check for t in results[1:]
    ):
        return
    update = {}
    residual(v, update)
    if update["light_z"] <= 0:
        return
    previous = {
        k: initial[k] for k in ("fit", "holdout", "depth", "alternative", "alt_error")
    }
    update.update(
        depth=float(d),
        width=float(w),
        shift=float(d * slope - r),
        outer=v[5:].tolist(),
        inner=[float(i)] if j < 0.02 else [float(i), float(i + (1 - i) * j)],
        fit=float(train),
        holdout=float(check),
        before_refinement=previous,
        baseline_fit=float(baseline),
        baseline_holdout=float(held),
    )
    if abs(q - d) > 0.08 * (hi - lo):
        update.update(alternative=q, alt_error=float(held))
    return model(v), update

"""Estimate how far normals near each rim interpolate along a straight wall."""

import numpy as np


def patterns():
    # Additional collinear vertices between the first and last interior
    # rings have equal meridional normals, so only the endpoints matter.
    yield ()
    for u in np.arange(0.05, 1, 0.05):
        yield (round(float(u), 3),)
    for u in [
        0.025,
        0.04,
        0.06,
        0.08,
        0.1,
        0.125,
        0.15,
        0.2,
        0.25,
        0.3,
        1 / 3,
        0.4,
        0.45,
    ]:
        yield (u, 1 - u)


def layout(views, params, lathe):
    front = next(v for v in views if v.name == "front")
    n = len(front.mask)
    y, x = np.where(front.mask)
    ids = (x // 11 + 2 * (y // 11)) % 4 != 0
    y, x = y[ids][::3], x[ids][::3]
    target = front.rgb[y, x].mean(1)
    floor = np.percentile(target, 2)

    def score(outer, w):
        m = lathe(params, w, (params[1] - params[0]) * 0.75, n, outer=outer)
        normals = m.render("front", n)[1][y, x]
        mat = np.c_[normals, np.ones(len(y))]
        use = target > floor + 1
        for _ in range(3):
            light = np.linalg.lstsq(mat[use], target[use], rcond=None)[0]
            pred = mat @ light
            use = pred > floor
        return float(abs(np.maximum(pred, floor) - target).mean())

    def test(a):
        return min(score(a, w) for w in (2, 5, 9))

    errors = {a: test(a) for a in patterns()}
    best = min(errors, key=errors.get)
    if best:
        start = best[0]
        end = best[-1]
        for i in range(3):
            step = 0.025 / (2**i)
            for lo in (start - step, start, start + step):
                for hi in (end - step, end, end + step):
                    if 0.01 <= lo <= hi <= 0.99:
                        key = (lo,) if lo == hi else (lo, hi)
                        if key not in errors:
                            errors[key] = test(key)
            best = min(errors, key=errors.get)
            start, end = best[0], best[-1]
    return best, errors[best], errors[()]


def choose(views, params, info, fit, lathe):
    """Keep a simple model unless both training and unseen errors drop."""
    original = fit(views, params, info)
    if info["faceted"] or info["fit"] < 0.8 or info["fit"] > 22:
        return original
    outer, error, raw = layout(views, params, lathe)
    if raw - error < 0.15 or error > raw * 0.8:
        outer = ()
    if error > 3:
        return original
    mirror = tuple(1 - x for x in outer[::-1])
    # A smooth cylindrical wall only changes normal at the ends. Check
    # matched spacing, no interior rings and independently subdivided walls.
    choices = list(dict.fromkeys([mirror, (), (0.5,), (1 / 3, 2 / 3)]))
    options = [(original, dict(info), (), ())]
    for inner in choices:
        if not outer and not inner:
            continue
        record = {}
        trial = fit(views, params, record, outer=outer, inner=inner)
        options.append((trial, record, outer, inner))
        if record["fit"] < 0.48 and record["holdout"] < 0.4 and inner == mirror:
            break
    winner = min(options, key=lambda row: row[1]["fit"])
    best = winner[1]
    if best["fit"] >= 0.82 * info["fit"] or best["holdout"] >= 0.86 * info["holdout"]:
        winner = options[0]
    trial, selected, outside, inside = winner
    info.update(selected)
    info.update(outer=list(outside), inner=list(inside), layouts=len(options))
    # Disagreement across similarly supported variants matters even if
    # every variant has a sharp optimum when evaluated in isolation.
    for _, other, _, _ in options:
        if (
            abs(other["depth"] - info["depth"]) > 0.12 * (params[1] - params[0])
            and other["holdout"] < info["alt_error"]
        ):
            info.update(alternative=other["depth"], alt_error=other["holdout"])
    return trial

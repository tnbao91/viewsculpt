"""A second optimizer to test sensitivity to initial depth and symmetry."""

import numpy as np
from curve_fit import score, spline
from scipy.optimize import minimize


def search(center, start, data, seed=31):
    mid = (len(data[0][-1]) - 1) / 2
    B = spline()
    sign = np.array([1, -1, 1])

    def quality(q, soft):
        path = B @ q[:15].reshape(5, 3)
        coords = (path - mid) * sign
        other = coords.copy()
        other[:, 0] = 2 * (q[16] - mid) - coords[:, 0]
        other[:, 2] += q[17]
        return np.array(
            [
                [
                    score((points @ R.T) * sign + mid, q[15], *args, soft)
                    for R, *args in data
                ]
                for points in (coords, other)
            ]
        )

    def objective(q):
        p = q[:15].reshape(5, 3)
        delta = p - start
        regular = (
            0.12 * np.sum(delta * delta)
            + 0.5 * np.sum(np.diff(delta, 2, axis=0) ** 2)
            + 0.8 * q[17] ** 2
            + 8 * (q[15] - 0.65) ** 2
        )
        return regular - quality(q, soft).sum()

    bounds = [
        (x - b, x + b) for x, b in zip(start.ravel(), np.tile([1.4, 1.6, 4.5], 5))
    ] + [(0.44, 0.94), (center - 0.55, center + 0.55), (-1.45, 1.45)]
    lower, upper = np.array(bounds).T
    rng = np.random.default_rng(seed)
    best = None
    for offset in [0.0, 1.8, -0.9]:
        p = start.copy()
        p[:, 2] += offset
        mean = np.r_[p.ravel(), 0.66, center, 0.0]
        scale = np.r_[np.tile([0.28, 0.33, 0.6], 5), 0.1, 0.15, 0.37]
        C = np.diag(scale**2)
        for step in range(28):
            soft = max(0.035, 0.17 * 0.93**step)
            trial = np.clip(rng.multivariate_normal(mean, C, 64), lower, upper)
            trial[0] = mean
            loss = np.array([objective(x) for x in trial])
            keep = trial[np.argsort(loss)[:12]]
            mean = keep.mean(0)
            C = 0.5 * C + 0.5 * np.cov(keep.T) + np.diag((scale * 0.09) ** 2)
        soft = 0.044
        q = mean
        for iteration in range(3):
            delta = np.r_[np.tile([0.16, 0.15, 0.28], 5), 0.065, 0.05, 0.1]
            out = minimize(
                objective,
                q,
                method="Powell",
                bounds=list(
                    zip(np.maximum(q - delta, lower), np.minimum(q + delta, upper))
                ),
                options=dict(maxiter=4, xtol=0.003),
            )
            if out.fun < objective(q):
                q = out.x
        if best is None or objective(q) < objective(best):
            best = q
    return dict(
        points=best[:15].reshape(5, 3).tolist(),
        radius=best[15],
        center=best[16],
        dz=best[17],
        scores=quality(best, 0.044).tolist(),
    )


def accept(row):
    s = np.array(row["scores"])
    return bool(s[:, 0].sum() >= 10 and s[:, 1:].sum() >= 5 and s.sum(1).min() > 0)


if __name__ == "__main__":
    import json

    from curve_detect import seeds
    from curve_fit import prepare_data
    from curve_trial import dest, src, views

    rows = []
    data = prepare_data(src, views)
    for center, p in seeds(src, views):
        row = search(center, p, data)
        print(
            np.array(row["points"]).round(2),
            row["radius"],
            row["center"],
            row["dz"],
            np.array(row["scores"]).round(1),
            flush=True,
        )
        rows.append(row)
    (dest / "search.json").write_text(json.dumps(rows, indent=2))

"""Allow small independent displacements after the paired fit."""

import numpy as np
from curve_fit import score, spline
from curve_search import accept
from scipy.optimize import minimize


def adjust(row, data):
    mid = (len(data[0][-1]) - 1) / 2
    sign = np.array([1, -1, 1])
    B = spline()
    result = dict(row)
    scores = []
    paths = []
    for i in (0, 1):
        initial = np.array(row["points"])
        if i:
            initial[:, 0] = 2 * row["center"] - initial[:, 0]
            initial[:, 2] += row["dz"]
        if sum(row["scores"][i]) > 0:
            scores.append(row["scores"][i])
            paths.append(initial.tolist())
            continue
        r = row["radius"]

        def quality(delta):
            path = B @ (initial + delta.reshape(5, 3))
            coords = (path - mid) * sign
            return np.array(
                [
                    score((coords @ R.T) * sign + mid, r, *args, 0.044)
                    for R, *args in data
                ]
            )

        def objective(delta):
            return (
                -quality(delta).sum()
                + 0.22 * np.sum(delta**2)
                + 0.5 * np.sum(np.diff(delta.reshape(5, 3), 2, axis=0) ** 2)
            )

        best = np.zeros(15)
        for dz in [0.0, 0.45, -0.45, 1.2, -1.2]:
            x = np.tile([0.0, 0.0, dz], 5)
            out = minimize(
                objective,
                x,
                method="Powell",
                bounds=[(-0.52, 0.52), (-0.42, 0.42), (-2.0, 2.0)] * 5,
                options=dict(maxiter=6, xtol=0.01),
            )
            if out.fun < objective(best):
                best = out.x
        if quality(best).sum() <= 0:
            rng = np.random.default_rng(77)
            sigma = np.tile([0.4, 0.32, 0.7], 5)
            C = np.diag(sigma**2)
            mean = np.zeros(15)
            for dx in np.linspace(-1.4, 1.4, 9):
                for dy in np.linspace(-0.5, 0.5, 5):
                    for dz in np.linspace(-1.5, 1.5, 11):
                        cand = np.tile([dx, dy, dz], 5)
                        if objective(cand) < objective(best):
                            best = cand
            mean = best.copy()
            for _ in range(50):
                trials = np.clip(
                    rng.multivariate_normal(mean, C, 80), -sigma * 4, sigma * 4
                )
                trials[0] = best
                elite = trials[np.argsort([objective(x) for x in trials])[:15]]
                C = 0.55 * C + 0.45 * np.cov(elite.T) + np.diag((sigma * 0.08) ** 2)
                mean = elite.mean(0)
                best = elite[0]
        if quality(np.zeros(15)).sum() > 0:
            best = np.zeros(15)
        scores.append(quality(best).tolist())
        paths.append((initial + best.reshape(5, 3)).tolist())
    result.update(independent=paths, scores=scores)
    return result


def select(rows, data):
    selected = []
    for row in rows:
        s = np.array(row["scores"])
        if s[:, 0].sum() < 10 or s[:, 1:].sum() < 5:
            continue
        # Only adjust a disputed side if its front projection already has support.
        if np.any((s.sum(1) <= 0) & (s[:, 0] <= 0)):
            continue
        candidate = adjust(row, data)
        if accept(candidate):
            selected.append(candidate)
    return selected


if __name__ == "__main__":
    import json

    from curve_fit import prepare_data
    from curve_trial import dest, src, views

    rows = json.loads((dest / "controls.json").read_text())["otter"]
    results = select(rows, prepare_data(src, views))
    for r in results:
        print(np.round(r["scores"], 1))
    (dest / "adjust.json").write_text(json.dumps(results, indent=2))

"""Refine diffuse surface detail by diffusing offsets over mesh edges."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags

from ..fusion.clay_grid import variation
from ..fusion.clay_math import distance, grad, pooled_light
from ..mesh import Mesh
from ..mesh.surface import guard


def texture_fraction(views):
    """Fraction of interior pixels with local contrast above four gray levels."""
    count = total = 0
    for view in views:
        gray = view.rgb.mean(2)
        inside = nd.binary_erosion(view.mask, iterations=4)
        contrast = abs(gray - nd.gaussian_filter(gray, 1.35))
        count += np.count_nonzero(contrast[inside] > 4)
        total += np.count_nonzero(inside)
    return count / max(total, 1)


def diffusion(v, f):
    # A closed, consistently oriented surface supplies both directions of each edge.
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    w = 1 / np.maximum(np.linalg.norm(v[i] - v[j], axis=1), 0.25)
    adj = coo_matrix((w, (i, j)), shape=(len(v),) * 2).tocsr()
    degree = adj.sum(1).A1
    if np.any(degree <= 0):
        raise ValueError("Isolated surface vertex")
    return diags(0.65 / degree) @ adj + diags(np.full(len(v), 0.35))


def diffuse(matrix, offsets, passes):
    for _ in range(passes):
        offsets = matrix @ offsets
    return offsets


def proposals(mesh, views, data):
    n = len(views[0].mask)
    v = mesh.vertices * (n / 2)
    f = mesh.faces
    kernel = diffusion(v, f)
    transpose = kernel.T
    v = 0.25 * v + 0.75 * (kernel @ v)
    prior = variation(v, f, 42)
    fields = [distance(a.mask) for a in views]
    # Spread both the gradient and the displacement, without coupling nearby
    # sheets that are far apart along the mesh.
    for passes, rate in [(14, 0.095), (5, 0.047), (2, 0.021)]:
        anchor = v
        moment = energy = offset = 0
        for j in range(22):
            _, g, _ = grad(
                v,
                f,
                data,
                clip=12,
                normal_prior=prior,
                contours=(350, fields),
                grazing=True,
            )
            a = diffuse(transpose, g, passes)
            moment = 0.8 * moment + 0.2 * a
            energy = 0.94 * energy + 0.06 * (a * a).sum(1, keepdims=True)
            offset = 0.99 * offset - rate * (1 - 0.92 * j / 22) * moment / np.sqrt(
                energy + 5
            )
            v = anchor + diffuse(kernel, offset, passes)
    yield "diffusion", v * (2 / n), {}

    # Visibility changes can end a line search early. Score the final iterate
    # independently and retain the earlier proposal if it scores better.
    def objective(x):
        d = diffuse(kernel, x.reshape(-1, 3), 4)
        loss, g, _ = grad(v + d, f, data, clip=6, normal_prior=prior)
        return loss + 5 * x @ x, diffuse(transpose, g, 4).ravel() + 10 * x

    result = minimize(
        objective,
        np.zeros(v.size),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=26, maxcor=6, maxls=5, maxfun=42, ftol=1e-9),
    )
    if result.nit and np.isfinite(result.x).all():
        d = diffuse(kernel, result.x.reshape(-1, 3), 4)
        yield (
            "fine",
            (v + d) * (2 / n),
            dict(iterations=int(result.nit), termination=str(result.message)),
        )


def refine_detail(mesh, views, before):
    from ..fusion.clay import evaluate, gaps, measure

    fraction = texture_fraction(views)
    report = dict(fraction=fraction, selected=None, before=before, trials=[])
    if fraction < 0.10:
        report["reason"] = "Insufficient local contrast"
        return mesh, report
    n = len(views[0].mask)
    samples = []
    data = []
    holes = []
    for view in views:
        z, g = mesh.render(view.name, n)
        img = view.rgb.mean(2)
        inner = nd.binary_erosion(view.mask)
        use = inner & np.isfinite(z)
        samples.append((g[use], img[use]))
        data.append((view.R, img, inner))
        holes.append(list(gaps(view.mask)))
    light = pooled_light(samples)
    data = [(*row, *light) for row in data]
    initial, iou, filled = evaluate(mesh, views, data, holes)
    winner = mesh
    best = before
    for stage, positions, info in proposals(mesh, views, data):
        trial = dict(stage=stage, **info)
        report["trials"].append(trial)
        try:
            vertices, checks = guard(mesh.vertices, positions, mesh.faces)
            candidate = Mesh(vertices, mesh.faces)
            after = measure(candidate, views)
            errors, overlap, coverage = evaluate(candidate, views, data, holes)
            if not np.isfinite(after):
                raise ValueError("Invalid detail score")
            gain = initial - errors
            ok = bool(
                after < min(best, 0.99 * before)
                and gain.min() >= -0.05 * max(gain.sum(), 0)
                and np.all(overlap >= iou - 0.002)
                and np.all(coverage <= np.minimum(0.5, filled + 0.02))
            )
            trial.update(
                error=after,
                delta_iou=(overlap - iou).tolist(),
                gain=gain.tolist(),
                surface=checks,
                accepted=ok,
            )
            if ok:
                winner, best = candidate, after
                report["selected"] = stage
        except ValueError as exc:
            trial.update(accepted=False, reason=str(exc)[:180])
    return winner, report

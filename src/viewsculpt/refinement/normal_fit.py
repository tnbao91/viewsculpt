"""Fit one scalar per vertex along fixed surface normals using camera shading."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize

from ..fusion.clay_grid import variation
from ..fusion.clay_math import distance, grad, pooled_light
from ..mesh import Mesh, normals
from ..mesh.surface import guard
from .detail import diffuse, diffusion


def symmetric(views):
    from ..fusion.clay import bilateral

    masks = {v.name: v.mask for v in views}
    if not {"front", "back", "left", "right", "top"} <= masks.keys() or not bilateral(
        views
    ):
        return False
    for name, other in (("left", "right"), ("bottom", "bottom")):
        if name in masks:
            m = masks[name]
            if np.count_nonzero(m ^ masks[other][:, ::-1]) > 0.002 * m.sum():
                return False
    return True


def propose(obj, views, *, mirror, weight=45):
    from ..fusion.clay import reflected_data

    n = len(views[0].mask)
    data = []
    samples = []
    for view in views:
        z, p = obj.render(view.name, n)
        mask = nd.binary_erosion(view.mask)
        img = view.rgb.mean(2)
        use = mask & np.isfinite(z)
        if use.sum() < 24 or img[use].std() < 2:
            raise ValueError("Insufficient shading for normal fit")
        data.append((view.R, img, mask))
        samples.append((p[use], img[use]))
    light = pooled_light(samples)
    data = [(*x, *light) for x in data]
    if mirror:
        data += reflected_data(data)
    v = obj.vertices * n / 2
    f = obj.faces
    directions = normals(v, f)
    kernel = diffusion(v, f)
    transpose = kernel.T
    prior = variation(v, f, weight)
    fields = [distance(view.mask) for view in views]

    def objective(offset):
        shift = diffuse(kernel, offset, 3)
        # The raster contour force is a surrogate gradient at visibility jumps.
        loss, g, _ = grad(
            v + directions * shift[:, None],
            f,
            data,
            clip=5,
            normal_prior=prior,
            contours=(600, fields),
        )
        projected = diffuse(transpose, (g * directions).sum(1), 3)
        return loss + 50 * offset @ offset, projected + 100 * offset

    result = minimize(
        objective,
        np.zeros(len(v)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=16, maxcor=5, maxls=6, maxfun=26, ftol=1e-9),
    )
    if not result.nit or not np.isfinite(result.x).all():
        raise ValueError("No finite normal fit")
    shift = diffuse(kernel, result.x, 3)
    if abs(shift).max() > 1.5:
        raise ValueError("Excessive normal offset")
    positions, stats = guard(obj.vertices, (v + directions * shift[:, None]) * 2 / n, f)
    return Mesh(positions, f), dict(
        mirror=mirror,
        iterations=int(result.nit),
        termination=str(result.message),
        max_shift=float(abs(shift).max()),
        surface=stats,
    )


def pin_gaps(mesh, candidate, views):
    """Freeze projections inside each aperture and fade back into the fitted surface."""
    from ..fusion.clay import gaps

    weight = np.ones(len(mesh.vertices))
    for view in views:
        openings = list(gaps(view.mask))
        if not openings:
            continue
        n = len(view.mask)
        x, y, _ = (mesh.vertices @ view.R.T * (n / 2)).T
        mid = (n - 1) / 2
        field = nd.distance_transform_edt(~np.logical_or.reduce(openings))
        d = nd.map_coordinates(field, [mid - y, mid + x], order=1, cval=n)
        weight = np.minimum(weight, np.clip((d - 2) / 3, 0, 1))
    if np.all(weight == 1):
        return None
    v = mesh.vertices + weight[:, None] * (candidate.vertices - mesh.vertices)
    positions, checks = guard(mesh.vertices, v, mesh.faces)
    return Mesh(positions, mesh.faces), dict(
        pinned=int((weight == 0).sum()), surface=checks
    )


def refine(mesh, views):
    import trimesh

    from ..fusion.clay import measure
    from .envelope import compare

    mirror = symmetric(views)
    candidate, info = propose(mesh, views, mirror=mirror)
    before = measure(mesh, views)
    after = measure(candidate, views)
    drift, holes = compare(mesh, candidate, views)
    if max(holes, default=0) > 0.02 and after < before:
        retry = pin_gaps(mesh, candidate, views)
        if retry is not None:
            candidate, info["gap_retry"] = retry
            info["gap_retry"].update(initial_score=after, initial_holes=holes)
            after = measure(candidate, views)
            drift, holes = compare(mesh, candidate, views)
    original = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    final = trimesh.Trimesh(candidate.vertices, candidate.faces, process=False)
    if not original.is_volume or not final.is_volume or final.body_count != 1:
        raise ValueError("Invalid normal fit volume")
    ratio = float(final.volume / original.volume)
    if not np.isfinite([before, after, ratio]).all():
        raise ValueError("Nonfinite normal fit score")
    selected = bool(
        after < 0.99 * before
        and max(drift) < 0.002
        and max(holes, default=0) <= 0.02
        and 0.99 <= ratio <= 1.01
    )
    info.update(
        selected=selected,
        before=before,
        after=after,
        mask_drift=drift,
        hole_drift=holes,
        volume_ratio=ratio,
    )
    return (candidate if selected else mesh), info


def settle_outline(obj, views):
    """Spread boundary corrections widely to avoid sharp dents after a reflected fit."""
    from ..fusion.clay import measure
    from ..fusion.clay_math import boundary, fragments
    from .envelope import compare

    n = len(views[0].mask)
    v = obj.vertices * (n / 2)
    f = obj.faces
    kernel = diffusion(v, f)
    fields = [distance(view.mask) for view in views]
    for _ in range(3):
        gradient = np.zeros_like(v)
        for view, field in zip(views, fields, strict=True):
            ids, bary, _ = fragments(v @ view.R.T, f, n)
            gradient += boundary(ids, bary, f, field, len(v)) @ view.R
        v -= 3 * diffuse(kernel, gradient, 72)
    positions, checks = guard(obj.vertices, v * 2 / n, f)
    trial = Mesh(positions, f)
    before = measure(obj, views)
    after = measure(trial, views)
    drift, holes = compare(obj, trial, views)
    if not np.isfinite([before, after]).all():
        raise ValueError("Invalid contour score")
    selected = bool(
        after < before
        and max(drift) <= 0
        and min(drift) < 0
        and max(holes, default=0) <= 0
    )
    return (trial if selected else obj), dict(
        selected=selected, before=before, after=after, mask_drift=drift, surface=checks
    )

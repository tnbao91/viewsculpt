"""Fit a tubular sweep with optional narrow gap from orthographic images."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from scipy.linalg import block_diag
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..inputs.images import unit
from ..mesh import Mesh, normals
from ..mesh.surface import guard
from .clay_math import distance, grad, pooled_light


def basis(a, h):
    return np.stack(
        [np.ones_like(a)]
        + [fn(a * i) for i in range(1, h + 1) for fn in (np.sin, np.cos)],
        1,
    )


def seeds(views):
    from .clay import gaps

    # Only consider a closed sweep if a substantial opening can be seen.
    holes = []
    for v in views:
        if v.name not in ("front", "left", "top"):
            continue
        centers = []
        for gap in gaps(v.mask):
            if gap.sum() >= max(20, 0.035 * v.mask.sum()):
                centers.append((gap.sum(), np.array(nd.center_of_mass(gap))[::-1]))
        if centers:
            holes.append((sum(a for a, c in centers), v, centers))
    if not holes:
        raise ValueError("No substantial opening")
    _, view, centers = max(holes, key=lambda x: x[0])
    if len(centers) > 2:
        raise ValueError("Too many openings")

    n = len(views[0].mask)
    maps = {v.name: v.mask for v in views}
    masks = [maps[k] for k in ["front", "left", "top"]]
    ds = [nd.distance_transform_edt(m) for m in masks]
    radii = np.concatenate([d[skeletonize(m)] for d, m in zip(ds, masks, strict=True)])
    radius = np.median(radii)
    # Shift coordinate axes to (y,x,z) and intersect the three eroded projections.
    limit = radius * 0.79
    front, left, top = [d >= limit for d in ds]
    stride = max(1, n // 192)
    f, lft, tp = [m[::stride, ::stride] for m in (front, left, top)]
    core = f[:, :, None] & lft[:, None, :] & tp.T[None, :, :]
    if core.sum() > 500000:
        raise ValueError("Solid core is too broad")
    y, x, z = np.array(np.where(core)) * stride
    pts = (np.column_stack([x, y, z]) - (n - 1) / 2) * [1, -1, 1]
    if len(centers) == 1:
        return [path_seed(pts)], radius
    projected = pts @ view.R[:2].T * [1, -1] + (n - 1) / 2
    # Estimate two independent paths only when the openings are separated.
    dist = np.array([np.linalg.norm(projected - c, axis=1) for _, c in centers])
    group = dist.argmin(0)
    return [path_seed(pts[group == i]) for i in range(2)], radius


def path_seed(pts):
    if len(pts) < 40:
        raise ValueError("Too few interior samples for a closed path")
    c = np.mean(pts, axis=0)
    _, _, r = np.linalg.svd(pts - c, full_matrices=False)
    q = (pts - c) @ r.T
    a = np.arctan2(q[:, 1], q[:, 0])
    count = 64
    angles = np.arange(count) * 2 * np.pi / count
    index = np.rint(a * count / (2 * np.pi)).astype(int) % count
    good = np.unique(index)
    if len(good) < 0.8 * count:
        raise ValueError("Incomplete support along the closed path")
    points = np.array([np.median(pts[index == i], axis=0) for i in good])
    return angles[good], points, r[2]


def edges(mask):
    samples = []
    for axis in [0, 1]:
        coords = np.column_stack(np.where(np.diff(mask, axis=axis))).astype(float)
        coords[:, axis] += 0.5
        samples.append((coords[:, ::-1] - (len(mask) - 1) / 2) * [1, -1])
    return np.vstack(samples)


def optimize(views, paths, radius, h):
    coeff = np.vstack(
        [np.linalg.lstsq(basis(a, h), points, rcond=None)[0] for a, points, _ in paths]
    )
    t = np.arange(1024) * (2 * np.pi / 1024)
    b = block_diag(*[basis(t, h) for path in paths])
    data = [
        (v.R[:2], edges(v.mask)) for v in views if v.name in ("front", "top", "left")
    ]
    for _ in range(16):
        # Each observed contour sample should be one radius away from
        # the nearest projected centerline. Reassign matches every step.
        positions = b @ coeff
        rows = []
        for R, s in data:
            p = positions @ R.T
            d, i = cKDTree(p).query(s)
            g = unit(p[i] - s) @ R
            jac = (b[i, :, None] * g[:, None, :]).reshape(len(i), -1)
            rows.append(np.c_[jac, -np.ones(len(i)), radius - d])
        A = np.vstack(rows)
        A *= np.minimum(1, 1 / np.maximum(abs(A[:, -1:]), 1e-8)) ** 0.5
        gram = A.T @ A
        reg = (
            np.r_[np.tile(np.repeat((np.arange(2 * h + 1) + 1) // 2, 3), len(paths)), 0]
            ** 2
        )
        step = np.linalg.solve(gram[:-1, :-1] + np.diag(1 + reg), gram[:-1, -1])
        coeff += step[:-1].reshape(-1, 3)
        radius += step[-1]
        if np.max(abs(step)) < 0.0005:
            break
    return coeff, radius, np.mean(abs(A[:, -1]))


def sweep(n, coeff, axis, radius, h):
    nu, nv = 256, 64
    path = basis(np.arange(nu) * 2 * np.pi / nu, h) @ coeff
    tangent = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    x = unit(np.cross(axis, tangent))
    y = np.cross(tangent, x)
    theta = np.arange(nv) * 2 * np.pi / nv
    v = path[:, None, :] + radius * (
        np.cos(theta)[None, :, None] * x[:, None, :]
        + np.sin(theta)[None, :, None] * y[:, None, :]
    )
    i = np.arange(nu * nv).reshape(nu, nv)
    j, k = np.roll(i, -1, axis=1), np.roll(i, -1, axis=0)
    l2 = np.roll(k, -1, axis=1)
    f = np.array([[i, j, k], [k, j, l2]]).transpose(0, 2, 3, 1).reshape(-1, 3)
    return Mesh(v.reshape(-1, 3) * 2 / n, f)


def tube(views, h, paths, r):
    n = len(views[0].mask)
    coeff, radius, error = optimize(views, paths, r, h)
    if not (1.5 < radius < n / 5 and 0.6 * r < radius < 1.5 * r and error < 0.65):
        raise ValueError("Contour fit rejected")
    parts = []
    for c, (_, _, axis) in zip(np.split(coeff, len(paths)), paths, strict=True):
        obj = sweep(n, c, axis, radius, h)
        vertices, _ = guard(obj.vertices, obj.vertices, obj.faces)
        t = trimesh.Trimesh(vertices, obj.faces, process=False)
        if not t.is_volume or t.euler_number != 0:
            raise ValueError("Invalid tube")
        parts.append(t)
    if len(paths) == 2:
        if "manifold" not in getattr(trimesh.boolean, "engines_available", ()):
            raise ValueError("Missing manifold engine")
        t = trimesh.boolean.union(parts, engine="manifold")
        if not t.is_volume or t.body_count != 1 or t.euler_number != -2:
            raise ValueError("Disconnected or welded paths")
        vertices, _ = guard(t.vertices, t.vertices, t.faces)
    return Mesh(vertices, np.asarray(t.faces)), dict(
        seed=float(r),
        radius=float(radius),
        error=float(error),
        paths=len(paths),
        harmonics=h,
    )


def illumination(obj, views):
    n = len(views[0].mask)
    data = []
    samples = []
    for view in views:
        z, p = obj.render(view.name, n)
        mask = nd.binary_erosion(view.mask)
        img = view.rgb.mean(2)
        use = mask & np.isfinite(z)
        if use.sum() < 24 or img[use].std() < 2:
            raise ValueError("No visible shading")
        samples.append((p[use], img[use]))
        data.append((view.R, img, mask))
    light = pooled_light(samples)
    return data, samples, light


class LocalMismatch(ValueError):
    """A contiguous region cannot be explained by the fitted light."""


def residuals(obj, views):
    """An open slit can project inside the silhouette in all cameras.
    Check for coherent unexplained shading before accepting a closed surface.
    """
    data, samples, (lit, dark) = illumination(obj, views)
    counts = []
    for v, (_, img, mask), (directions, values) in zip(
        views, data, samples, strict=True
    ):
        pred = np.maximum(
            directions @ lit[:3] + lit[3], directions @ dark[:3] + dark[3]
        )
        inside = mask & np.isfinite(obj.render(v.name, len(mask))[0])
        bad = np.zeros_like(mask)
        bad[inside] = abs(pred - values) > 28
        regions = nd.label(bad, structure=np.ones((3, 3)))[0]
        counts.append(int(np.bincount(regions.ravel())[1:].max(initial=0)))
    if max(counts) >= max(6, len(views[0].mask) // 20):
        raise LocalMismatch("Localized shading mismatch. A closed sweep may hide a gap")
    return counts


def polish(obj, views, h=6, width=2):
    n = len(views[0].mask)
    data, _, light = illumination(obj, views)
    data = [(*x, *light) for x in data]
    v = obj.vertices * (n / 2)
    f = obj.faces
    directions = normals(v, f)
    fields = [distance(s.mask) for s in views]
    # Fourier modes around and along the loop prevent local shading noise
    # from creating folds. This parameterization only exists before union.
    A = basis(np.arange(256) * 2 * np.pi / 256, h)
    B = basis(np.arange(64) * 2 * np.pi / 64, width)
    shape = (A.shape[1], B.shape[1])

    def motion(x):
        return (A @ x.reshape(shape) @ B.T).ravel()

    def objective(x):
        step = motion(x)
        loss, g, _ = grad(
            v + step[:, None] * directions, f, data, clip=5, contours=(600, fields)
        )
        gx = (g * directions).sum(1) + 5 * step
        return loss + 2.5 * (step @ step), (A.T @ gx.reshape(256, 64) @ B).ravel()

    res = minimize(
        objective,
        np.zeros(np.prod(shape)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=35, maxls=8, maxfun=55),
    )
    step = motion(res.x)
    if not np.isfinite(step).all() or abs(step).max() > n / 40:
        raise ValueError("Excessive offset")
    p, stats = guard(obj.vertices, (v + directions * step[:, None]) * 2 / n, f)
    return Mesh(p, f)


def coverage(obj, views, *, initial=False):
    from .clay import gaps

    iou = []
    for view in views:
        m = np.isfinite(obj.render(view.name, len(view.mask))[0])
        if any(m[g].mean() > (0.12 if initial else 0.025) for g in gaps(view.mask)):
            raise ValueError("Sweep obstructs a visible opening")
        iou.append(float((m & view.mask).sum() / (m | view.mask).sum()))
    return iou


def fit(views):
    """Use the three different projections for shape and all views for scoring."""
    from .clay import measure

    paths, radius = seeds(views)
    best = np.inf
    winner = None
    for h in (1, 2, 5):
        try:
            obj, info = tube(views, h, paths, radius)
            if min(coverage(obj, views, initial=True)) < 0.94:
                continue
            score = measure(obj, views)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if score < best:
            winner = obj, info
            best = score
    if winner is None:
        raise ValueError(
            "No supported closed sweep. Check silhouettes and surface dependencies."
        )
    obj, info = winner
    trace = [best]
    if len(paths) == 1:
        for _ in range(3):
            try:
                trial = polish(obj, views)
                score = measure(trial, views)
                if not score < 0.999 * best or min(coverage(trial, views)) < 0.94:
                    break
            except (ValueError, np.linalg.LinAlgError):
                break
            best = score
            obj = trial
            trace.append(best)
    overlap = coverage(obj, views)
    t = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    if not t.is_volume or t.body_count != 1 or t.euler_number != 2 - 2 * len(paths):
        raise ValueError("Invalid closed sweep surface")
    if (
        min(overlap) < 0.98
        or np.mean(overlap) < 0.99
        or best > 3 * sum(v.mask.sum() for v in views)
    ):
        raise ValueError("Closed sweep does not explain all views")
    try:
        counts = residuals(obj, views)
    except LocalMismatch:
        if len(paths) != 1:
            raise
        from ..geometry.open_arc import resolve

        try:
            obj, arc, overlap, counts = resolve(obj, views)
        except ValueError as reason:
            raise ValueError(f"Localized shading mismatch: {reason}") from reason
        info["arc"] = arc
        trace.append(arc["after"])
    info.update(
        iou=overlap,
        scores=trace,
        euler=2 if "arc" in info else int(t.euler_number),
        residual_regions=counts,
    )
    return obj, info


def compete(views, winner):
    from ..refinement.envelope import compare
    from .clay import measure

    size = len(views[0].mask)
    try:
        obj, report = fit(views)
        if winner is not None:
            v, f, _, extra = winner
            old = Mesh(v * 2 / size, f)
            before = measure(old, views)
            drift, holes = compare(old, obj, views)
            report.update(previous_score=before, mask_drift=drift, hole_drift=holes)
            if not (
                report["scores"][-1] < 0.8 * before
                and max(drift) < 0.003
                and max(holes, default=0) < 0.015
            ):
                extra["sweep"] = dict(report, selected=False)
                return winner
            report["previous"] = extra["initialization"]
            record = extra["comparison"]
        else:
            record = {}
        record["sweep"] = dict(error=report["scores"][-1], euler=report["euler"])
        return (
            obj.vertices * size / 2,
            obj.faces,
            [],
            dict(
                fusion="clay",
                initialization="sweep",
                comparison=record,
                sweep=dict(report, selected=True),
            ),
        )
    except (ValueError, np.linalg.LinAlgError):
        return winner

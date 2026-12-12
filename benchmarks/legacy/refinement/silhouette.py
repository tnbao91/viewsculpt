"""Fit bounded, smooth 3D displacements to calibrated silhouette residuals."""

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from ..inputs.images import ROT
from ..mesh import Mesh


def contour(mask):
    return np.argwhere(mask & ~nd.binary_erosion(mask))


def observations(name, mask, z):
    """Symmetric boundary matches back-projected at the visible surface depth."""
    visible = np.isfinite(z)
    n = len(z)
    source = contour(visible)
    target = contour(mask)
    missing = mask & ~visible
    extra = visible & ~mask
    metrics = dict(
        iou=float((visible & mask).sum() / (visible | mask).sum()),
        missing_px=int(missing.sum()),
        extra_px=int(extra.sum()),
    )
    if not len(source):
        metrics["edge_p95_px"] = float(n)
        return metrics, None
    d1, t = cKDTree(target).query(source)
    d2, s = cKDTree(source).query(target)
    metrics["edge_p95_px"] = float(np.percentile(np.r_[d1, d2], 95))
    a = np.vstack([source, source[s]])
    b = np.vstack([target[t], target])
    R = ROT[name]
    xy = (a[:, ::-1] - (n - 1) / 2) * [1, -1]
    xyz = np.column_stack([xy, z[tuple(a.T)]]) @ R * (2 / n)
    delta = (b - a)[:, ::-1] * [1, -1] * (2 / n)
    # Large unmatched components need a different seed, not a long stretch.
    delta *= np.minimum(
        1, 0.05 / np.maximum(1e-8, np.linalg.norm(delta, axis=1, keepdims=True))
    )
    worst = int(np.argmax(np.linalg.norm(b - a, axis=1)))
    metrics["largest_gap"] = dict(
        surface_xyz=xyz[worst].tolist(),
        rendered_xy=a[worst, ::-1].tolist(),
        target_xy=b[worst, ::-1].tolist(),
    )
    return metrics, (xyz, delta @ R[:2], abs(R[:2]).sum(axis=0))


def displacement(vertices, votes):
    """Average visible-axis votes on a fixed world grid, fading far from contours."""
    grid = np.zeros((65, 65, 65, 6))
    for xyz, delta, axes in votes:
        indices = np.clip(np.rint(xyz * 28 + 32), 0, 64).astype(int)
        np.add.at(
            grid,
            tuple(indices.T),
            np.hstack([delta, np.broadcast_to(axes, delta.shape)]),
        )
    field = nd.gaussian_filter(grid, (1.65, 1.65, 1.65, 0))
    field = field[..., :3] / (field[..., 3:] + 0.016)
    coords = (vertices * 28 + 32).T
    return np.column_stack(
        [
            nd.map_coordinates(channel, coords, order=1)
            for channel in np.moveaxis(field, -1, 0)
        ]
    )


def safe_step(mesh, offset):
    """Reject inverted or severely compressed faces before scoring a proposal."""

    def areas(v):
        a, b, c = v[mesh.faces.T]
        return np.cross(b - a, c - a)

    before = areas(mesh.vertices)
    for step in (1, 0.5, 0.25, 0.125, 0.0625):
        v = mesh.vertices + step * offset
        if not np.isfinite(v).all():
            return None
        after = areas(v)
        if ((before * after).sum(axis=1) >= 0.25 * (before**2).sum(axis=1)).all():
            return Mesh(v, mesh.faces)
    return None


def measure(mesh, masks, render):
    views = {}
    votes = []
    for name, mask in masks.items():
        z, _ = render(mesh, name)
        views[name], vote = observations(name, mask, z)
        if vote is not None:
            votes.append(vote)
    ious = [m["iou"] for m in views.values()]
    mean = float(np.mean(ious))
    worst = min(ious)
    edge = float(np.mean([m["edge_p95_px"] for m in views.values()]))
    # Prefer balanced fits and penalize long contour errors relative to image size.
    score = 0.75 * mean + 0.25 * worst - edge / len(next(iter(masks.values())))
    return dict(
        score=score, mean_iou=mean, min_iou=worst, edge_p95_px=edge, views=views
    ), votes


def refine(mesh, masks, render, steps, *, target_mean=0.97, target_min=0.95):
    best, votes = measure(mesh, masks, render)
    history = [dict(**best, accepted=True)]
    for _ in range(steps):
        if not votes or best["min_iou"] == 1:
            break
        offset = displacement(mesh.vertices, votes)
        candidate = safe_step(mesh, offset)
        if candidate is None:
            history.append(dict(accepted=False, reason="unsafe_faces"))
            break
        trial, new_votes = measure(candidate, masks, render)
        accepted = trial["score"] > best["score"] + 1e-6 and all(
            trial["views"][k]["iou"] >= m["iou"] - 0.002
            for k, m in best["views"].items()
        )
        if best["mean_iou"] >= target_mean and best["min_iou"] >= target_min:
            accepted = (
                accepted
                and trial["mean_iou"] >= target_mean
                and trial["min_iou"] >= target_min
            )
        history.append(dict(**trial, accepted=accepted))
        if not accepted:
            break
        mesh, best, votes = candidate, trial, new_votes
    return mesh, best, history

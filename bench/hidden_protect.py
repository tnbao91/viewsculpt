"""Complete inner surfaces of four separated supports from their outer profiles."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix, diags

from viewsculpt.arches import detect, runs, slices
from viewsculpt.mesh import Mesh
from viewsculpt.surface import guard


def displacement(m, vs, tree):
    """Use diametrically opposite surface hits to bound inner support radii."""
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    bottom, top, r = detect(vs)
    data, split = slices(m, vs, bottom, top, r)
    rows = np.array(list(data))
    if len(rows) < 4:
        raise ValueError("Sparse leg profiles")
    table = gaussian_filter1d(np.stack(list(data.values()))[:, :, :4], 1, axis=0)
    masks = {v.name: v.mask for v in vs}
    spans = table.copy()
    errors = []
    offsets = []
    for h, j in enumerate(rows):
        if not top <= j <= bottom:
            continue
        a, b = [runs(masks[k][j]) for k in ("front", "left")]
        if len(a) != 2 or len(b) != 2:
            continue
        spans[h, :, 0] = np.repeat(a.mean(1) - 0.5, 2)
        spans[h, :, 1] = np.tile(b.mean(1) - 0.5, 2)
        if j <= bottom - 4:
            errors.extend(data[j][:, 4])
            offsets.extend(np.linalg.norm(spans[h, :, :2] - table[h, :, :2], axis=1))
    if len(errors) < 12:
        raise ValueError("Insufficient paired spans")
    # Flat profiles bias an ellipse fit. On rounded, offset legs, a combined
    # silhouette may instead span two legs with different centers.
    use_span = bool(np.median(errors) > 0.04 or np.median(offsets) < 0.08 * r)
    if use_span:
        table = gaussian_filter1d(spans, 1, axis=0)
    v = m.vertices * n / 2
    f = m.faces
    y = mid - v[:, 1]
    xz = v[:, [0, 2]] + mid
    ids = np.flatnonzero((y >= top - 7) & (y < bottom - 1))
    delta = np.zeros_like(v)
    # A local widening followed by narrowing is evidence of a real pad.
    # Bound shrinkage near these rows, even where an inner surface is hidden.
    protection = np.ones(len(v))
    for k in ("front", "left"):
        widths = np.array(
            [
                np.diff(runs(masks[k][j]), axis=1)[:, 0]
                for j in range(top, bottom + 1)
                if len(runs(masks[k][j])) == 2
            ]
        )
        if len(widths) < 5:
            continue
        bump = (
            widths
            - np.maximum(
                np.minimum.accumulate(widths, axis=0),
                np.minimum.accumulate(widths[::-1], axis=0)[::-1],
            )
        ).max(1)
        for j in np.flatnonzero(bump > 2):
            protection = np.minimum(
                protection, np.clip((abs(y - top - j) - r * 0.55) / (r * 0.5), 0, 1)
            )
    tree.init(v, f)
    for k, part in enumerate(table.transpose(1, 2, 0)):
        idx = ids[
            ((xz[ids, 0] >= split[0]) == (k // 2 == 1))
            & ((xz[ids, 1] >= split[1]) == (k % 2 == 1))
        ]
        if not len(idx):
            raise ValueError("Missing leg quadrant")
        p = np.column_stack([np.interp(y[idx], rows, s) for s in part])
        u = xz[idx] - p[:, :2]
        rad = np.linalg.norm(u, axis=1)
        inward = (u / p[:, 2:]) * [1 - 2 * (k // 2), 1 - 2 * (k % 2)]
        w = (
            np.clip((inward.min(1) + 0.1) * 3, 0, 1)
            * np.clip((y[idx] - top + 7) / 7, 0, 1)
            * np.clip((bottom - y[idx] - 1) / 5, 0, 1)
        )
        w *= np.clip((2 - np.linalg.norm(u / p[:, 2:], axis=1)) * 2, 0, 1)
        center = v[idx].copy()
        center[:, [0, 2]] = p[:, :2] - mid
        direction = (center - v[idx]) / np.maximum(rad[:, None], 0.01)
        direction[rad < 0.01] = [1, 0, 0]
        hit = tree.intersect_ray_first(v, f, center, direction)[1]
        radii = []
        for signs in ([-1, 1, 1], [1, 1, -1]):
            side = tree.intersect_ray_first(v, f, center, direction * signs)[1]
            radii.append(np.where(np.isfinite(side), side, hit))
        hit = np.minimum(hit, np.mean(radii, axis=0))
        excess = np.nan_to_num(rad - hit, nan=0)
        delta[idx] = direction * (w * np.clip(excess, 0, 3))[:, None]
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    W = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v)))
    W = diags(1 / np.maximum(1, W.sum(1).A1)) @ W
    for j in range(4):
        delta = 0.5 * (delta + W @ delta)
    faces = f[np.any(np.linalg.norm(delta[f], axis=2) > 0, axis=1)]
    if not len(faces):
        raise ValueError("No excess radius")
    centers = v[faces].mean(1)
    seen = np.zeros(len(faces), bool)
    for view in vs:
        rays = np.tile(view.R[2], (len(centers), 1))
        seen |= tree.intersect_ray_first(v, f, centers + 1e-5 * rays, rays)[0] < 0
    free = np.ones(len(v))
    # Keep the contour neighborhood rigid where support and body overlap.
    free[y < top - 5] = 0
    free[faces[seen]] = 0
    for view in vs:
        y, x = np.where(view.mask)
        origins = np.column_stack([x - mid, mid - y, np.full(len(y), n)]) @ view.R
        rays = np.tile(-view.R[2], (len(y), 1))
        face_ids = tree.intersect_ray_first(v, f, origins, rays)[0]
        free[f[face_ids[face_ids >= 0]]] = 0
    for j in range(3):
        free = np.minimum(free, W @ free)
    return delta * protection[:, None] * free[:, None] * 2 / n, use_span


def limit(m, d):
    v = m.vertices
    f = m.faces

    def cross(x):
        a, b, c = x[f.T]
        return np.cross(b - a, c - a)

    N = cross(v)
    for j in range(30):
        bad = (N * cross(v + d)).sum(1) < 0.25 * (N * N).sum(1)
        if not bad.any():
            break
        d[np.unique(f[bad])] *= 0.5
    else:
        raise ValueError("Unstable triangle orientation")
    return v + d


def refine(m, vs):
    if len(vs) != 5 or {v.name for v in vs} != {
        "front",
        "back",
        "left",
        "right",
        "top",
    }:
        raise ValueError("Requires five views without a bottom observation")
    import igl

    if not hasattr(igl, "AABB") or not hasattr(igl.AABB, "intersect_ray_first"):
        raise ValueError("Ray queries unavailable")
    delta, span = displacement(m, vs, igl.AABB())
    # Repairing an intersection can rotate a neighboring triangle. Recheck
    # both properties on the very same float32 positions that will ship.
    original = m.vertices.astype("f").astype(float)
    checks = []
    for _ in range(5):
        v, report = guard(original, limit(m, delta), m.faces)
        checks.append(report)
        delta = v - m.vertices
        if np.allclose(limit(m, delta), v, rtol=0, atol=1e-12):
            break
    else:
        raise ValueError("Could not preserve triangle orientation after repair")
    if any(c["fallback"] for c in checks):
        raise ValueError("Surface repair failed")
    obj = Mesh(v, m.faces, m.colors)
    n = len(vs[0].mask)
    worst = 0.0
    for view in vs:
        a = m.render(view.name, n)[0]
        b = obj.render(view.name, n)[0]
        mask = np.isfinite(a)
        if not np.array_equal(mask, np.isfinite(b)):
            raise ValueError("Input silhouette changed")
        worst = max(worst, float(np.max(abs(a[mask] - b[mask]), initial=0)))
    if worst > 0.1:
        raise ValueError(f"Input depth changed by {worst:.3f} px")
    count = int(np.count_nonzero(np.linalg.norm(delta, axis=1) > 1e-7))
    return obj, dict(
        selected=bool(count),
        centers="mask" if span else "ellipse",
        moved=count,
        depth_max=worst,
        surface=checks,
    )

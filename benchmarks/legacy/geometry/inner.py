"""Complete inner surfaces of four separated supports from their outer profiles."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix, diags

from ..mesh import Mesh
from ..mesh.surface import guard
from .arches import detect, runs, slices


def protect_widths(masks, top, bottom, r, y):
    """Preserve local widenings, including pads facing the opposite leg."""
    protection = np.ones(len(y))
    evidence = []
    for k in ("front", "left"):
        spans = [runs(masks[k][j]) for j in range(top, bottom + 1)]
        rows = [i for i, s in enumerate(spans) if len(s) == 2]
        if len(rows) < 5:
            continue
        widths = np.array([np.diff(spans[i], axis=1)[:, 0] for i in rows])
        before = np.minimum.accumulate(widths, axis=0)
        after = np.minimum.accumulate(widths[::-1], axis=0)[::-1]
        bump = (widths - np.maximum(before, after)).max(1)
        # Two facing contours may each move by only one pixel. Look for a
        # sustained local dip in the gap, even if neither width is conclusive.
        gap = np.array([spans[i][1, 0] - spans[i][0, 1] for i in rows])
        dip = (
            np.minimum(
                np.maximum.accumulate(gap), np.maximum.accumulate(gap[::-1])[::-1]
            )
            - gap
        )
        narrow = dip >= max(2, 0.85 * dip.max())
        keep = np.zeros_like(narrow)
        for i in range(1, len(rows) - 1):
            if rows[i + 1] - rows[i - 1] == 2 and narrow[i - 1 : i + 2].all():
                keep[i - 1 : i + 2] = True
        evidence.append((rows, bump > 2, keep))
    # Strong width evidence already localizes a wide pad. Do not expand the
    # protected region with a second, weaker shoulder on a different view.
    strong = np.array(
        [rows[i] for rows, broad, _ in evidence for i in np.flatnonzero(broad)]
    )
    for axis, (rows, broad, keep) in enumerate(evidence):
        other = [
            rows2[i]
            for k, (rows2, _, keep2) in enumerate(evidence)
            if k != axis
            for i in np.flatnonzero(keep2)
        ]
        for i in np.flatnonzero(broad | keep):
            if not broad[i] and np.any(abs(rows[i] - strong) <= r):
                continue
            distance = abs(y - top - rows[i])
            # With two views locating the same small neck, constrain only
            # its measured rows. Leave room to refit the neighboring arcs.
            paired = not broad[i] and any(abs(rows[i] - j) <= 2 for j in other)
            if paired:
                falloff = 1 - 0.6 * np.clip(1 - distance / (0.35 * r), 0, 1)
            else:
                falloff = np.clip((distance - r * 0.55) / (r * 0.5), 0, 1)
            protection = np.minimum(protection, falloff)
    return protection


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
    protection = protect_widths(masks, top, bottom, r, y)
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
    # Also pin triangles that cover an observed pixel only at their edge.
    for view in vs:
        y, x = np.where(view.mask)
        origins = np.column_stack([x - mid, mid - y, np.full(len(y), n)]) @ view.R
        rays = np.tile(-view.R[2], (len(y), 1))
        face_ids = tree.intersect_ray_first(v, f, origins, rays)[0]
        free[f[face_ids[face_ids >= 0]]] = 0
    for j in range(3):
        free = np.minimum(free, W @ free)
    delta *= protection[:, None] * free[:, None] * 2 / n
    return regularize(m, delta), use_span


def regularize(m, d):
    # Constrain fixed vertices while reducing sharp variation in suggested
    # offsets and suppressing small pre-existing folds in the same region.
    i, j = m.faces.ravel(), np.roll(m.faces, 1, axis=1).ravel()
    weights = 1 / np.maximum(
        1e-6, np.linalg.norm(m.vertices[i] - m.vertices[j], axis=1)
    )
    W = csr_matrix((weights, (i, j)), shape=(len(d),) * 2)
    W = diags(1 / np.maximum(W.sum(1).A1, 1.0e-8)) @ W
    idx = np.flatnonzero(np.linalg.norm(d, axis=1) > 1.0e-8)
    z = d + 0.5 * m.vertices
    for _ in range(10):
        t = W @ z - z
        z[idx] += 0.42 * (t - 0.85 * (W @ t))[idx]
    out = d.copy()
    out[idx] = z[idx] - 0.5 * m.vertices[idx]
    if not len(idx):
        return out
    # Restore the slowly varying part of the lost displacement without
    # reintroducing individual folds. Diffuse only between movable vertices.
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=W.shape)[idx][:, idx]
    graph = diags(1 / np.maximum(1, graph.sum(1).A1)) @ graph
    residual = (d - out)[idx]
    for _ in range(12):
        residual = 0.5 * (residual + graph @ residual)
    candidate = out.copy()
    candidate[idx] += 1.6 * residual
    # A local correction can destabilize sliver faces. Keep the original
    # filtered proposal if the orientation limiter cannot converge.
    try:
        limit(m, candidate.copy())
    except ValueError:
        return out
    return candidate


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
    n = len(vs[0].mask)
    original = [m.render(view.name, n)[0] for view in vs]
    for attempt in range(4):
        obj, checks = repair(m, delta)
        worst = 0.0
        conflicts = []
        for view, a in zip(vs, original, strict=True):
            b = obj.render(view.name, n)[0]
            mask = np.isfinite(a)
            if not np.array_equal(mask, np.isfinite(b)):
                raise ValueError("Input silhouette changed")
            err = np.zeros_like(a)
            err[mask] = abs(a[mask] - b[mask])
            worst = max(worst, float(err.max()))
            if err.max() > 0.1:
                conflicts.append((view, err > 0.03))
        if not conflicts:
            break
        if attempt == 3 or sum(int(mask.sum()) for _, mask in conflicts) > max(
            4, n // 8
        ):
            raise ValueError(f"Input depth changed by {worst:.3f} px")
        delta = regularize(m, freeze_conflicts(m, obj, conflicts, n, attempt))
    count = int(
        np.count_nonzero(
            np.linalg.norm(obj.vertices - m.vertices.astype("f"), axis=1) > 1e-7
        )
    )
    return obj, dict(
        selected=bool(count),
        centers="mask" if span else "ellipse",
        moved=count,
        depth_max=worst,
        surface=checks,
        local_retries=attempt,
    )


def freeze_conflicts(m, obj, conflicts, n, attempt):
    """Keep a margin around each changed input ray before retrying repair."""
    from scipy.spatial import cKDTree

    mid = (n - 1) * 0.5
    held = np.ones(len(m.vertices))
    for view, mask in conflicts:
        y, x = np.where(mask)
        tree = cKDTree(np.stack([x - mid, mid - y], 1))
        dist = tree.query(m.vertices @ view.R[:2].T * n / 2)[0]
        held = np.minimum(held, np.clip((dist - 2 - attempt) / 3, 0, 1))
    return (obj.vertices - m.vertices) * held[:, None]


def repair(m, delta):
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
    return Mesh(v, m.faces, m.colors), checks


def four_sections(vertices, faces, levels, split):
    """Require one closed contour per quadrant at every sample height."""
    from scipy.sparse.csgraph import connected_components

    for height in levels:
        above = vertices[:, 1] > height
        mask = above[faces]
        crossing = faces[mask.any(1) & ~mask.all(1)]
        if not len(crossing):
            return False
        a = crossing.ravel()
        b = np.roll(crossing, 1, axis=1).ravel()
        keep = above[a] != above[b]
        edges = np.sort(np.stack([a[keep], b[keep]], axis=1), axis=1)
        unique, ids, counts = np.unique(
            edges, axis=0, return_inverse=True, return_counts=True
        )
        if np.any(counts != 2):
            return False
        u, v = ids.reshape(-1, 2).T
        adj = csr_matrix((np.ones(len(u)), (u, v)), shape=(len(unique),) * 2)
        n, labels = connected_components(adj, directed=False)
        if n != 4:
            return False
        p, q = vertices[unique.T]
        t = (height - p[:, 1]) / (q[:, 1] - p[:, 1])
        xz = (p + (q - p) * t[:, None])[:, [0, 2]] - split
        codes = 2 * (xz[:, 0] > 0) + (xz[:, 1] > 0)
        if np.unique(codes).size != 4:
            return False
        for k in range(4):
            pts = xz[labels == k]
            if np.unique(codes[labels == k]).size != 1 or np.ptp(pts, axis=0).min() < 4:
                return False
    return True


def without_belly(m, vs):
    """Permit independent leg completion only for separated, well fitted arcs."""
    bottom, top, r = detect(vs)
    data, split = slices(m, vs, bottom, top, r)
    rows = [row[:, 4] for j, row in data.items() if top + 1 <= j <= bottom - 4]
    if len(rows) < 4 or np.percentile(rows, 90) > 0.05:
        raise ValueError("Insufficient rounded support evidence")
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    levels = mid - np.linspace(top + 1, bottom - 4, 5)
    if not four_sections(m.vertices * n / 2, m.faces, levels, split - mid):
        raise ValueError("Expected four independent support contours")
    result, report = refine(m, vs)
    report["independent_sections"] = len(levels)
    return result, report

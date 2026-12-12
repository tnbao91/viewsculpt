"""Curved horizontal sections for five silhouettes without depth estimates."""

import numpy as np
from scipy import ndimage as nd


def evidence(views, *, facets=None):
    if len(views) != 5 or any(
        v.depth is not None or v.normal is not None for v in views
    ):
        return
    by = {v.name: v for v in views}
    if set(by) != {"front", "back", "left", "right", "top"}:
        return
    top = by["top"].mask
    if not np.array_equal(nd.binary_fill_holes(top), top):
        return
    y, x = np.nonzero(top)
    if not len(x):
        return
    w, h = np.ptp(x) + 1, np.ptp(y) + 1
    if min(w, h) < 24 or min(w, h) < 0.75 * max(w, h):
        return
    v, u = np.ogrid[: len(top), : len(top)]
    disk = (
        np.hypot((u - x.min() + 0.5) * 2 / w - 1, (v - y.min() + 0.5) * 2 / h - 1) < 1
    )
    overlap = (top & disk).sum() / (top | disk).sum()
    candidate = None
    if facets is not None and overlap < 0.98:
        from .faceted import fit

        candidate = fit(top)
    if overlap < 0.965 and candidate is None:
        return
    # A round plinth alone cannot establish curvature above it. Require
    # shading variation across the interior in both perpendicular images.
    for name, reverse in [("front", "back"), ("left", "right")]:
        a = by[name]
        if not np.array_equal(a.mask, by[reverse].mask[:, ::-1]):
            return
        widths = a.mask.sum(1)
        rows = np.where(widths >= 0.3 * widths.max())[0]
        if len(rows) < 0.28 * len(top):
            return
        # Abrupt stacks of prisms on a disk admit both square and round
        # interpretations, even with smoothly interpolated vertex normals.
        # Require evidence of taper across several different spans.
        if len(np.unique(widths[rows])) < 5:
            return
        transitions = np.abs(np.diff(widths[rows]))
        if transitions.max() > 0.28 * widths.max():
            return
        count = 0
        for row in rows:
            pix = np.flatnonzero(a.mask[row])
            if np.ptp(pix) + 1 != len(pix):
                continue
            edge = len(pix) // 8
            rgb = a.rgb[row, pix[edge:-edge]].astype(float)
            if (
                np.ptp(rgb, axis=0).max() >= 12
                and (abs(np.diff(rgb, axis=0)).max(1) > 0.5).mean() > 0.25
            ):
                count += 1
        if count < len(rows) * 0.35:
            return
    if candidate is not None:
        facets.update(candidate)
        return candidate["top_iou"]
    return float(overlap)


def round_slices(field, profile=None):
    """Clip broad convex layers and reject loss of projected coverage."""
    n = len(field)
    x, z = np.ogrid[:n, :n]
    axes = None
    if profile and "sides" in profile:
        from .faceted import section_axes

        axes = section_axes(profile)
    trial = field.copy()
    count = 0
    modified = np.zeros(n, dtype=bool)
    for y in range(1, n - 1):
        a = trial[:, y, :]
        mask = a > 0
        if mask.sum() < 128:
            continue
        u, v = np.where(mask)
        w, h = np.ptp(u) + 1, np.ptp(v) + 1
        if min(w, h) < 10 or mask.sum() < (0.47 if axes is not None else 0.78) * w * h:
            continue
        if np.any(np.diff(np.unique(u)) > 1) or np.any(np.diff(np.unique(v)) > 1):
            continue
        a0 = (x - 0.5 * (u.min() + u.max())) / (w * 0.5)
        a1 = (z - 0.5 * (v.min() + v.max())) / (h * 0.5)
        if axes is None:
            r = np.hypot(a0, a1)
        else:
            r = np.maximum.reduce([a0 * i + a1 * j for i, j in axes])
        # Already round layers can carry the sole evidence for the outer
        # rim. Re-fitting them from raster bounds can erode a thin pedestal.
        if (mask & (r >= 1)).sum() < 0.045 * mask.sum():
            continue
        np.minimum(a, (1 - r) * 0.5 * min(w, h), out=a)
        count += 1
        modified[y] = True
    if count < n * 0.2:
        return 0
    # Reduce stair steps between adjacent sections without blending
    # across a sudden shoulder or flattening the top of a narrow rim.
    occupied = field > 0
    spans = np.stack((occupied.any(0).sum(1), occupied.any(2).sum(0)), axis=1)
    keep = (spans.min(1) > 10) & (
        np.abs(np.diff(spans, axis=0, prepend=spans[:1])).max(1) <= 3
    )
    weight = nd.gaussian_filter1d(
        nd.binary_erosion(keep, iterations=2).astype("f"), 0.8
    )
    weight[~modified] = 0
    for i in range(0, n, 16):
        block = trial[i : i + 16]
        filtered = nd.gaussian_filter1d(np.clip(block, -3, 3), 1.6, axis=1)
        block += weight[None, :, None] * (filtered - block)
    for axis in range(3):
        a = field.max(axis) > 0
        b = trial.max(axis) > 0
        if (a ^ b).sum() > 0.02 * a.sum():
            return 0
    field[:] = trial
    return count

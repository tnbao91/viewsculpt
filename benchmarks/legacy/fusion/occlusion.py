"""Check proposed free space against all three silhouette projections."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes


def discontinuity(view):
    for axis in (0, 1):
        m = np.moveaxis(view.mask, axis, 0)
        z = np.moveaxis(view.depth, axis, 0)
        if np.any(m[1:] & m[:-1] & (abs(np.diff(z, axis=0)) > 6)):
            return True
    return False


def impact(solid, remaining):
    removed = int(np.count_nonzero(solid) - np.count_nonzero(remaining))
    lost = sum(
        int(np.count_nonzero(solid.any(i) & ~remaining.any(i))) for i in range(3)
    )
    return removed, lost


def carve(field, views, hull, pairs, pts, faces, fit):
    limit = np.full_like(field, 3)
    solid = field > 0
    stats = {}
    # Compare two independently registered caps, holding the input maps fixed.
    for view in views:
        if not discontinuity(view):
            continue
        i = int(np.argmax(abs(view.R[2])))
        cap, z = pairs[i][int(view.R[2, i])]
        alt, _ = fit(view, hull, preserve_jumps=True)
        if not np.any(cap - alt > 8):
            continue
        free = np.where(cap - alt > 8, alt - z + 3, 3)
        removed, lost = impact(solid, solid & (free > 0))
        # Reject views that explain little surplus volume per missing pixel.
        accept = removed > 60 * (lost + 1)
        stats[view.name] = dict(removed=removed, lost=lost, accepted=accept)
        if accept:
            np.minimum(limit, free, out=limit)
    if not any(x["accepted"] for x in stats.values()):
        raise ValueError("No supported free-space correction")
    delta = np.minimum(np.clip(limit, -3, 3) - field, 0)
    trial = field + nd.gaussian_filter(delta, 1)
    removed, lost = impact(solid, trial > 0)
    if removed <= 40 * (lost + 1):
        raise ValueError("Combined cut conflicts with silhouettes")
    v, f, *_ = marching_cubes(trial, 0, allow_degenerate=False)
    tm = trimesh.Trimesh(v, f, process=False)
    before = trimesh.Trimesh(pts, faces, process=False)
    if (
        not tm.is_watertight
        or tm.body_count != 1
        or tm.euler_number != before.euler_number
    ):
        raise ValueError("Cut would change mesh topology")
    return v, f, dict(views=stats, removed=removed, lost=lost)

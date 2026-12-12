"""Propose a 3D opening for persistent, separately visible branches."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes


def spans(mask):
    widths = []
    rows = 0
    for row in mask:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        sizes = edges[1::2] - edges[::2]
        sizes = sizes[sizes > max(2, len(row) / 48)]
        if len(sizes) > 1:
            rows += 1
            widths.extend(sizes)
    return rows, float(np.percentile(widths, 25)) if widths else 0.0


def proposal(views):
    masks = {v.name: v.mask for v in views}
    n = len(masks["front"])
    front = spans(masks["front"] & masks["back"][:, ::-1])
    side = spans(masks["left"] & masks["right"][:, ::-1])
    # Use the more often separated projection to bound the depth of the other.
    if min(front[0], side[0]) < n / 8:
        return None
    radius = min(n / 18, 0.44 * min(front[1], side[1]))
    if radius < 3:
        return None
    return dict(
        axis=2 if side[0] >= front[0] else 0,
        radius=round(radius),
        split_rows=[front[0], side[0]],
    )


def shrink(field, info):
    solid = field > 0
    original = [solid.any(i) for i in range(3)]
    inside = nd.distance_transform_edt(solid)
    attempts = info["attempts"] = []
    for radius in dict.fromkeys(round(info["radius"] * k) for k in (1, 0.8, 0.6)):
        if radius < 2 or inside.max() < radius:
            continue
        distance = nd.distance_transform_edt(inside < radius)
        cap = nd.gaussian_filter(radius + 0.3 - distance, 0.8)
        trial = np.minimum(field, cap).astype("f")
        keep = trial > 0
        loss = [
            float((m & ~keep.any(i)).sum() / m.sum()) for i, m in enumerate(original)
        ]
        record = dict(radius=radius, loss=loss)
        attempts.append(record)
        if max(loss) > 0.055:
            continue
        v, f, *_ = marching_cubes(trial, 0, allow_degenerate=False)
        tm = trimesh.Trimesh(v, f, process=False)
        record.update(euler=int(tm.euler_number), bodies=int(tm.body_count))
        if tm.body_count != 1 or not tm.is_watertight:
            continue
        info["selected"] = radius
        return v, f
    raise ValueError("Opening would lose silhouette coverage or split the mesh")

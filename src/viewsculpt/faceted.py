"""Infer a regular polygon from the overhead silhouette."""

import numpy as np
from scipy import ndimage as nd


def normals(count, phase):
    angles = phase + np.arange(count) * (2 * np.pi / count)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def fit(mask):
    row, col = np.nonzero(mask)
    if not len(row):
        return
    w, h = np.ptp(col) + 1, np.ptp(row) + 1
    if (
        min(w, h) < 38
        or min(w, h) < 0.82 * max(w, h)
        or not 0.47 < mask.sum() / (w * h) < 0.88
    ):
        return
    if not np.array_equal(nd.binary_fill_holes(mask), mask):
        return
    cx, cz = (col.max() + col.min()) / 2, (row.max() + row.min()) / 2
    y, u_grid = np.ogrid[: len(mask), : len(mask)]
    x, z = u_grid - cx, y - cz
    disk = np.hypot(x * 2 / w, z * 2 / h) < 1
    disk_iou = (mask & disk).sum() / (mask | disk).sum()
    if disk_iou > 0.98:
        return
    # Projection of the boundary has a maximum in each vertex direction.
    ring = nd.binary_dilation(mask) ^ nd.binary_erosion(mask)
    v, u = np.where(ring)
    if not (~mask[ring]).any():
        return
    cx, cz = col.mean(), row.mean()
    x, z = u_grid - cx, y - cz
    points = np.column_stack((u - cx, v - cz))
    theta = np.arange(360) * np.pi / 180
    contour = points[mask[ring]]
    support = np.max(contour @ np.stack((np.cos(theta), np.sin(theta))), axis=0)
    best = None
    for count in range(4, 13):
        phase = (
            np.angle(np.mean(support * np.exp(1j * count * theta))) / count
            + np.pi / count
        )
        for offset in np.deg2rad(np.arange(-2, 2.01, 0.25)):
            angle = phase + offset
            axes = normals(count, angle)
            dist = np.max(points @ axes.T, 1)
            # Estimate the apothem between the inside and outside edges.
            r = (
                np.quantile(dist[mask[ring]], 0.97)
                + np.quantile(dist[~mask[ring]], 0.03)
            ) / 2
            err = int(np.sum((dist <= r) ^ mask[ring]))
            if best is None or err < best[0]:
                best = (err, count, angle, r)
    _, count, angle, r = best
    axes = normals(count, angle)
    polygon = np.maximum.reduce([x * i + z * j for i, j in axes]) <= r
    iou = (polygon & mask).sum() / (polygon | mask).sum()
    if iou < 0.982 or iou < disk_iou + 0.012:
        return
    return dict(sides=count, angle=float(angle), top_iou=float(iou))


def section_axes(info):
    k = info["sides"]
    # Scale the half-planes so the polygon touches all four bounds.
    vertices = normals(k, info["angle"] - np.pi / k)
    axes = normals(k, info["angle"])
    # An odd polygon's bounding box is offset from its circumcentre.
    mid = (vertices.max(0) + vertices.min(0)) / 2
    return (axes * np.ptp(vertices, axis=0) / 2) / (np.cos(np.pi / k) - axes @ mid)[
        :, None
    ]

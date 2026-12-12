"""Recover a broad upper panel from orthogonal profiles and a visible top edge."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from ..fusion.multiview import topology
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors, project
from .sections import spans


def supports(front, side):
    a, b = front.mask, side.mask
    n = len(a)
    if not (a.any() and b.any()):
        raise ValueError("Empty profile")
    start = np.flatnonzero(a.any(1))[0]
    if not b[start].any():
        raise ValueError("Unsupported height")
    widths = a.sum(1)
    end = start + np.argmax(widths[start : start + max(1, n // 8)])
    width = widths[end]
    if width < 0.35 * n or widths[min(start + 1, end) : end + 1].min() < width * 0.12:
        raise ValueError("Not a broad upper surface")
    neck = np.flatnonzero(widths[end:] < 0.38 * width)
    if not len(neck):
        raise ValueError("No narrow attachments")
    cut = end + neck[0]
    if (
        cut + 5 >= n
        or not 0.14 * width < cut - start < 0.72 * width
        or widths[cut : cut + 5].max() > 0.4 * width
        or widths[cut:].max() < 0.65 * width
    ):
        raise ValueError("No distinct lower assembly")
    necks = spans(a[cut + 2])
    if (
        len(necks) != 2
        or np.diff(necks).min() < 3
        or necks[1, 0] - necks[0, 1] < 0.23 * width
    ):
        raise ValueError("Need two separated supports")
    center = (necks[0, 1] + necks[1, 0]) // 2
    if not nd.binary_fill_holes(a)[cut + 2, center]:
        raise ValueError("No enclosed opening")
    return int(start), int(cut), int(width)


def detect(front, side, top):
    a, b = front.mask, side.mask
    n = len(a)
    start, cut, width = supports(front, side)
    if any(len(spans(row)) != 1 for row in b[start:cut]) or any(
        len(spans(row)) != 1 for row in a[start + 3 : cut - 2]
    ):
        raise ValueError("Interrupted cross section")
    z, x = np.where(b[start:cut])[1], np.where(a[start:cut])[1]
    lo, hi = int(z.min()), int(z.max() + 1)
    lft, rgt = int(x.min()), int(x.max() + 1)
    depth = hi - lo
    if (
        hi >= n
        or depth < 10
        or depth > 0.52 * width
        or b[start:cut].sum(1).max() < 0.6 * depth
    ):
        raise ValueError("No shallow profile")
    cols = np.arange(lft + 3, rgt - 3)
    low = top.mask.argmax(0)
    if (
        np.median(abs(low[cols] - lo)) > 0.26 * depth
        or not top.mask[hi, cols].mean() > 0.8
    ):
        raise ValueError("Unsupported orientation")
    # The rim of a rounded panel is dark before the lower surface reappears.
    grey = top.rgb.max(2).astype(float)
    grad = nd.gaussian_filter(grey, 1, order=(1, 0))
    window = max(int(0.55 * depth), 4)
    begin = hi - window
    edges = begin + np.argmax(grad[begin : hi + 3], axis=0)
    x = np.arange(n)
    good = (
        (grad[edges, x] > 16)
        & (x >= lft + 3)
        & (x < rgt - 3)
        & (edges >= hi - 0.35 * depth)
        & (edges <= hi + 1)
    )
    if good.sum() < 0.7 * width or np.ptp(edges[good]) > 0.38 * depth:
        raise ValueError("No consistent top edge")
    lower = nd.gaussian_filter1d(np.interp(x, cols, low[cols]), 2)
    upper = nd.gaussian_filter1d(np.interp(x, x[good], edges[good]), 2)
    upper += hi - upper[cols].max()
    if (upper[cols] - lower[cols]).min() < 0.4 * depth:
        raise ValueError("Uncertain thickness")
    return tuple(map(int, (start, cut, lft, rgt, lo, hi))), lower, upper


def rebuild(m, views):
    vs = {v.name: v for v in views}
    front, side, top = vs["front"], vs["left"], vs["top"]
    n = len(top.mask)
    (start, cut, left, right, lo, hi), lower, upper = detect(front, side, top)
    a, b = front.mask.copy(), side.mask.copy()
    if not np.array_equal(a[:cut], vs["back"].mask[:cut, ::-1]) or not np.array_equal(
        b[:cut], vs["right"].mask[:cut, ::-1]
    ):
        raise ValueError("Opposing contours disagree")
    a[cut:] = False
    b[cut:] = False
    margin = 5
    if min(start, left, lo, n - right, n - hi) < margin:
        raise ValueError("Clipped")
    # Require substantial evidence of collapsed thickness in the middle.
    front_z = m.render("front", n)[0]
    ii, jj = np.indices(a.shape)
    patch = (
        a
        & (ii > start + 0.25 * (cut - start))
        & (ii < cut - 0.18 * (cut - start))
        & (jj > left + 0.2 * (right - left))
        & (jj < right - 0.2 * (right - left))
    )
    if not patch.any():
        raise ValueError("Empty panel")
    observed = front_z[patch] + n / 2
    deficit = np.median(upper[jj[patch]] - observed)
    if not np.isfinite(deficit) or deficit < 0.24 * (hi - lo):
        raise ValueError("Panel thickness already supported")

    def field(mask):
        return nd.distance_transform_edt(mask) - nd.distance_transform_edt(~mask)

    offset = np.array([start - margin, left - margin, lo - margin])
    shape = np.array([cut, right, hi]) + margin - offset
    if np.prod(shape) > 3500000:
        raise ValueError("Profile too large")
    Y, X, Z = np.indices(shape, dtype=np.int32) + offset[:, None, None, None]
    depth = upper[X] - lower[X]
    if depth.min() < 2:
        raise ValueError("Folded profile")
    h = nd.map_coordinates(
        field(b), [Y, (Z + 0.5 - lower[X]) / depth * (hi - lo) + lo - 0.5], order=1
    )
    h = np.minimum(h, field(b)[Y, Z])
    w = nd.gaussian_filter(np.minimum(field(a)[Y, X], h), (2.6, 2.3, 1.6))
    pts, tri, *_ = marching_cubes(w, 0.023, allow_degenerate=False)
    pts = (pts + offset - (n - 1) / 2)[:, [1, 0, 2]] * [1, -1, 1]
    obj = trimesh.Trimesh(pts, tri, process=False)
    if obj.volume < 0:
        obj.invert()
    mesh = trimesh.Trimesh(m.vertices * (n / 2), m.faces, process=False)
    box = trimesh.creation.box([n * 2, n, n * 2])
    box.apply_translation([0, n - cut + 3.5, 0])
    piece = trimesh.boolean.difference([mesh, box], engine="manifold")
    out = trimesh.boolean.union([piece, obj], engine="manifold")
    result = Mesh((out.vertices * 2 / n).astype("f").astype(float), out.faces)
    return result, dict(
        bounds=[start, cut, left, right, lo, hi], deficit=float(deficit)
    )


def correct(m, views):
    trial, info = rebuild(m, views)
    before = [int(q.sum()) for q in errors(m, views)]
    if not sum(before):
        raise ValueError("No contour error")
    trial = project(trial, views, steps=5, passes=3)
    after = [int(q.sum()) for q in errors(trial, views)]
    if any(a > b for a, b in zip(after, before)) or sum(after) > 0.92 * sum(before):
        raise ValueError(f"Unconfirmed contours {after}")
    if topology(trial.vertices, trial.faces) != (1, 1) or len(
        conflicts(trial.vertices, trial.faces)[0]
    ):
        raise ValueError("Unsupported topology")
    return trial, dict(**info, selected=True, before=before, mask_errors=after)

"""Rebuild a folded, plain open shell only with multi-view photometric support."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from ..mesh import Mesh
from ..mesh.surface import conflicts
from . import meridian


def candidate(views):
    top, ox, oy, outer, rim, lit, dark = meridian.calibrate(views)
    gray = top.rgb.mean(2)
    cx, cy = meridian.center_of_opening(gray, ox, oy, outer)
    rad, z, loss = meridian.trace(gray, cx, cy, outer, lit, dark)
    n = len(gray)
    mid = (n - 1) / 2
    # Fit the complete exterior from all side contours. A stem, foot or
    # handle contradicts this hypothesis even if the rim looks circular.
    side = []
    for v in views:
        if v.name == "top":
            continue
        offset = {"front": ox, "back": 2 * mid - ox, "left": oy, "right": 2 * mid - oy}[
            v.name
        ]
        rows, cols = np.where(v.mask)
        for row in np.unique(rows)[2:]:
            xs = cols[rows == row]
            side.extend(
                [
                    (mid - row, offset - xs.min() + 0.5),
                    (mid - row, xs.max() - offset + 0.5),
                ]
            )
    a, b = np.array(side).T
    k, c = np.polyfit(a, a * a + b * b, 1)
    center = k / 2
    radius = np.sqrt(max(0, c + center**2))
    residual = abs(np.hypot(a - center, b) - radius)
    if (
        abs(radius - outer) > 0.04 * outer
        or residual.max() > 1.3
        or np.mean(residual) > 0.36
    ):
        raise ValueError("Nonuniform shell outline")
    if loss > 1.3 or np.hypot(cx - ox, cy - oy) + rad[z < -0.5].max() > radius - 2:
        raise ValueError("Insufficient inner wall evidence")
    # Bound temporary grid memory independently of image resolution.
    scale = max(1, n / 256)

    def axis(lo, hi):
        return (
            np.arange(np.floor(lo / scale) - 3, np.ceil(hi / scale) + 4, dtype="f")
            * scale
        )

    axes = [
        axis(ox - mid - radius, ox - mid + radius),
        axis(center - radius, rim),
        axis(oy - mid - radius, oy - mid + radius),
    ]
    x, y, w = axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :]
    rho = np.hypot(x + mid - ox, w + mid - oy)
    ceiling = rim + np.interp(np.hypot(x + mid - cx, w + mid - cy), rad, z).astype("f")
    bottom = center - np.sqrt(np.maximum(0, radius**2 - rho**2))
    if np.any((ceiling < rim - 0.5) & (ceiling - bottom < 2 * scale)):
        raise ValueError("Insufficient shell thickness")
    field = np.maximum(np.sqrt(rho**2 + (y - center) ** 2) - radius, y - ceiling)
    field = nd.gaussian_filter(field, 1.05)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(field), 0.001), field), 0, allow_degenerate=False
    )
    v = (
        ((v.astype(float) * scale + np.array([a[0] for a in axes])) * 2 / n)
        .astype("f")
        .astype(float)
    )
    p, q, r = v[f.T]
    if (p * np.cross(q, r)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f), lit, dark


def rebuild(m, views):
    if m.colors is not None:
        raise ValueError("Cannot transfer vertex colors")
    b, lit, dark = candidate(views)
    rows = {}
    for view in views:
        scores = []
        gray = view.rgb.mean(2)
        for mesh in (m, b):
            z, N = mesh.render(view.name, len(gray))
            fg = np.isfinite(z)
            use = nd.binary_erosion(view.mask & fg, iterations=2)
            if use.sum() < 128:
                raise ValueError("Small overlapping region")
            pred = np.maximum(N @ lit[:3] + lit[3], N @ dark[:3] + dark[3])
            err = abs(pred - gray)
            block = nd.uniform_filter(np.where(use, np.minimum(err, 50), 0.0), 9)
            scores.append(
                [
                    float((fg ^ view.mask).sum() / view.mask.sum()),
                    float(np.minimum(err[use], 20).mean()),
                    float(block.max()),
                ]
            )
        old, new = scores
        top = view.name == "top"
        if (
            new[0] > min(0.004, old[0] + 0.002)
            or new[1] > min(2.5 if top else 1.5, old[1] + 0.15)
            or new[2] > (12 if top else 5)
        ):
            raise ValueError("Inconsistent shell projection")
        rows[view.name] = scores
    avg = np.mean(list(rows.values()), axis=0)
    if avg[1, 0] > avg[0, 0] or avg[1, 1] > 0.8 * avg[0, 1]:
        raise ValueError("No multi-view improvement")
    for obj in (m, b):
        tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
        if not tm.is_volume or tm.euler_number != 2 or tm.body_count != 1:
            raise ValueError("Unsupported shell topology")
    bad, _ = conflicts(b.vertices, b.faces)
    if len(bad):
        raise ValueError("Intersecting shell")
    return b, dict(selected=True, method="reconstructed_shell", projections=rows)

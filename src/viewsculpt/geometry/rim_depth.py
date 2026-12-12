"""Estimate missing panel depth from a common rim across top-view scan lines."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.multiview import topology
from ..inputs.images import ROT, View
from ..mesh import Mesh
from ..mesh.surface import conflicts, guard
from .contour import errors, project
from .crossbar import correct, supports
from .sections import spans

CYCLE = ("front", "left", "back", "right")


def frames(views, *, max_ratio=0.65):
    by_name = {v.name: v for v in views}
    top = by_name["top"]
    for k, name in enumerate(CYCLE):
        group = [by_name[CYCLE[(j + k) % 4]] for j in range(4)]
        try:
            start, cut, width = supports(*group[:2])
        except ValueError:
            continue
        if any(
            not np.array_equal(group[i].mask[:cut], group[i + 2].mask[:cut, ::-1])
            for i in range(2)
        ):
            continue
        side = group[1].mask[start:cut]
        z = np.nonzero(side)[1]
        if z.size == 0 or np.ptp(z) > max_ratio * width:
            continue
        a = [View(key, v.rgb, v.mask) for key, v in zip(CYCLE, group)]
        a.append(View("top", np.rot90(top.rgb, k), np.rot90(top.mask, k)))
        yield name, a, start, cut, width


def inclined(views, cut, width):
    # The two possible support correspondences imply opposite slopes.
    # Test both against a continuous edge in the overhead image.
    u, v = [spans(q.mask[cut + 2]).mean(1) for q in views[:2]]
    if len(v) != 2 or np.ptp(v) < 0.10 * width:
        return None
    n = len(views[0].mask)
    g = nd.gaussian_filter(views[4].rgb.max(2).astype(float), 0.85, order=(1, 0))
    x = np.arange(round(u[0]), round(u[1]))
    candidates = []
    for sign in (-1, 1):
        slope = sign * np.ptp(v) / np.ptp(u)
        line = (np.arange(n) - u.mean()) * slope + v.mean()
        z = np.rint(line[x]).astype(int)
        steps = np.arange(5, int(width * 0.27))
        if z.min() < 2 or z.max() + steps[-1] >= n - 2:
            return None
        vals = g[z + steps[:, None], x]
        strength = abs(np.median(vals, axis=1))
        i = strength.argmax()
        candidates.append((strength[i], line + steps[i], np.mean(abs(vals[i]) > 15)))
    best, other = sorted(candidates, key=lambda q: q[0], reverse=True)
    if best[0] < 17 or best[0] < 2 * other[0] or best[2] < 0.65:
        return None
    return best[1]


def extent(views, start, cut, width):
    front, side, _, _, top = views
    active = front.mask[start:cut].any(0)
    x = np.flatnonzero(active)
    x = x[width // 7 : -(width // 7)]
    if len(x) < width * 0.55:
        raise ValueError("Incomplete upper section")
    low = top.mask.argmax(0)
    z = np.nonzero(side.mask[start:cut])[1]
    lo, hi = z.min(), z.max() + 1
    if lo < 3 or hi >= len(active) - 3:
        raise ValueError("Clipped")
    target = inclined(views, cut, width)
    if target is not None and hi + lo < len(active):
        depth = hi - lo - np.ptp(target[np.flatnonzero(active)])
        if 8 < depth < 0.36 * width:
            return float(depth), target - depth, True
    if low[x].min() < lo - 1:
        # A projecting base can hide the rear outline. Only use axial side
        # limits if the paired supports overlap and the top has a common rim.
        if (
            hi > len(active) / 2
            or hi - lo > 0.34 * width
            or len(spans(side.mask[cut + 2])) != 1
        ):
            raise ValueError("Hidden rear rim")
        grad = nd.gaussian_filter(top.rgb.max(2).astype(float), 0.85, order=(1, 0))
        if np.max(abs(np.median(grad[hi - 2 : hi + 2, x], axis=1))) < 10:
            raise ValueError("Unconfirmed axial edge")
        low = np.full_like(low, lo)
        return float(hi - lo), low, False
    if np.quantile(low[x], 0.05) > lo + 0.15 * width:
        raise ValueError("Unconfirmed rear rim")
    # Search relative to the rear boundary, so the edge stays coherent under yaw.
    steps = np.arange(max(7, int(0.09 * width)), int(0.36 * width))
    steps = steps[steps + low[x].max() < min(len(active) - 2, hi + 3)]
    if len(steps) < 4:
        raise ValueError("Insufficient range")
    grad = nd.gaussian_filter(top.rgb.max(2).astype(float), 0.85, order=(1, 0))
    values = grad[low[x] + steps[:, None], x]
    strength = abs(np.median(values, axis=1))
    ix = np.argmax(strength)
    if strength[ix] > 12 and 0 < ix < len(steps) - 1:
        rim = float(steps[ix]) + 0.5
    else:
        # Near an axial view the narrow projection independently constrains depth.
        if np.ptp(low[x]) > 0.22 * (hi - lo) or hi - lo > 0.35 * width:
            raise ValueError("No reliable edge")
        rim = float(hi - np.quantile(low[x], 0.95) - 1)
    if rim < 9 or rim > 0.36 * width or not top.mask[low[x] + int(rim), x].all():
        raise ValueError("Inconsistent depth")
    return rim, low, False


def warp(a, b, start, cut, rim, low, inclined_edge=False):
    n = len(b[0].mask)
    front = a.render("front", n)[0] + n / 2
    back = n / 2 - a.render("back", n)[0][:, ::-1]
    y, x = np.indices(front.shape)
    inside = (y >= start) & (y < cut) & np.isfinite(front) & np.isfinite(back)
    dist = nd.distance_transform_edt(inside)
    core = dist > 3
    peak = np.max(np.where(core, front, 0), axis=0)
    cols = core.any(0)
    gap = np.where(cols, rim + low - peak, 0)
    if cols.sum() < n * 0.2 or abs(np.median(gap[cols])) < 0.11 * rim:
        raise ValueError("No consistent deficit")
    sign = np.sign(np.median(gap[cols]))
    if sign < 0 and (not inclined_edge or np.median(gap[cols]) > -0.2 * rim):
        raise ValueError("Need a verified inclined rim")
    # A top edge is the peak over many rows. Discount uncertain displacement
    # on tilted surfaces where a straight extrusion would overfill the middle.
    shift = [
        np.median(back[i, core[i]] - low[core[i]])
        for i in range(start, cut)
        if core[i].sum() > 0.5 * cols.sum()
    ]
    inclined_surface = inclined_edge or (len(shift) > 3 and np.ptp(shift) > 0.12 * rim)
    margin = (
        min(2.5, 0.12 * rim)
        if inclined_surface and np.median(gap[cols]) < 0.4 * rim
        else 0.0
    )
    alpha = (
        np.clip(gap - margin, 0, 0.44 * rim)
        if sign > 0
        else np.clip(gap, -0.75 * rim, 0)
    )
    high = np.where(b[1].mask, x + 1, 0).max(1)
    offset = np.minimum(
        nd.gaussian_filter1d(alpha, 3)[None, :], high[:, None] - 0.5 - front
    )
    dz = nd.gaussian_filter(
        np.where(
            inside,
            sign * np.maximum(0, sign * offset) * np.clip(dist / (rim * 0.27), 0, 1),
            0,
        ),
        1.8,
    )
    v = a.vertices * n / 2
    X, Y, Z = (v * [1, -1, 1] + (n - 1) / 2).T
    nearest = tuple(
        nd.distance_transform_edt(~inside, return_indices=True, return_distances=False)
    )

    def at(z):
        return nd.map_coordinates(z, [Y, X], order=1)

    # Taper to zero on the rear sheet and outside the panel.
    upper = at(nd.gaussian_filter(front[nearest], 2))
    lower = at(nd.gaussian_filter(back[nearest], 2))
    v[:, 2] += at(dz) * np.clip((Z + 0.5 - lower) / np.maximum(2, upper - lower), 0, 1)
    vv, stats = guard(a.vertices, v * 2 / n, a.faces)
    if stats["fallback"]:
        raise ValueError("Unstable displacement")
    return project(Mesh(vv, a.faces), b, steps=4, passes=3), float(np.median(gap[cols]))


def recover(m, views, *, allow_rebuild=True):
    for name, b, start, cut, width in frames(views):
        R = ROT[name]
        a = Mesh(m.vertices @ R.T, m.faces)
        if allow_rebuild and name != "front":
            try:
                q, info = correct(a, b)
            except ValueError:
                pass
            else:
                trial = Mesh(q.vertices @ R, q.faces)
                info.update(
                    axis=name,
                    before=[int(c.sum()) for c in errors(m, views)],
                    mask_errors=[int(c.sum()) for c in errors(trial, views)],
                )
                return trial, info
        try:
            rim, low, inclined_edge = extent(b, start, cut, width)
            q, gap = warp(a, b, start, cut, rim, low, inclined_edge)
        except ValueError:
            continue
        trial = Mesh(q.vertices @ R, q.faces)
        before = [int(c.sum()) for c in errors(m, views)]
        after = [int(c.sum()) for c in errors(trial, views)]
        if any(x > y for x, y in zip(after, before)) or sum(after) >= sum(before):
            continue
        if topology(trial.vertices, trial.faces) != topology(
            m.vertices, m.faces
        ) or len(conflicts(trial.vertices, trial.faces)[0]):
            continue
        return trial, dict(
            selected=True,
            axis=name,
            rim=rim,
            deficit=gap,
            inclined_edge=inclined_edge,
            before=before,
            mask_errors=after,
        )
    raise ValueError("No supported panel depth repair")

"""Infer a sloped apron from the paired lower supports and two material boundaries."""

import numpy as np

from .curved_parts import compatible
from .paired_posts import trace
from .rim_depth import CYCLE, frames


def boundary(view, first, last, center, width):
    x = int(round(center))
    r = int(width * 0.11)
    if r < 1 or last - first < 7 or x - r < 0 or x + r > len(view.mask):
        return
    rgb = np.median(view.rgb[first:last, x - r : x + r].astype(float), axis=1)
    pigment = rgb / np.maximum(rgb.sum(1, keepdims=True), 1)
    early = np.median(pigment[:4], 0)
    late = np.median(pigment[-3:], 0)
    if (
        min(rgb[:4].sum(1).min(), rgb[-3:].sum(1).min()) < 22
        or np.linalg.norm(early - late) < 0.12
    ):
        return
    match = np.linalg.norm(pigment - late, axis=1) < 0.09
    if not match[-3:].all() or match.all():
        return
    return first + np.where(~match)[0][-1] + 0.5


def exposed(view, center, width, top, stop):
    """Look for a second lit surface below the front member."""
    x = int(round(center))
    r = int(0.085 * width)
    start = int(top) + 1
    if r < 1 or stop - start < 6 or x < r or x + r > len(view.mask):
        return False
    rgb = view.rgb[start:stop, x - r : x + r].astype(float)
    if np.mean(view.mask[start:stop, x - r : x + r]) < 0.92:
        return False
    brightness = np.median(rgb.max(2), 1)
    pivot = len(brightness) // 2
    lo = brightness[:pivot]
    hi = brightness[pivot:]
    # A continuous underside usually only darkens past the outer edge.
    contrast = np.max(hi[1:] - np.minimum.accumulate(hi[:-1]))
    return np.median(hi[1:]) > 0.58 * np.max(lo) and contrast > max(
        3, 0.07 * np.max(lo)
    )


def refine(field, views, report):
    for name, g, start, cut, width in frames(views, max_ratio=0.95):
        if name != report["axis"]:
            continue
        result = trace(g, cut, width)
        if result is None:
            return
        _, bottom, assignment, _, _, base, base_z = result
        n = len(field)
        # Foot centres in image coordinates, ordered by the paired depth spans.
        points = np.column_stack((base.mean(1), base_z[assignment].mean(1))) - 0.5
        rear, front = [
            points[m][np.argsort(points[m, 0])]
            for m in (assignment < len(base_z) // 2, assignment >= len(base_z) // 2)
        ]
        u = rear[1] - rear[0]
        if np.linalg.norm(u) < 1:
            return
        u /= np.linalg.norm(u)
        v = np.array([-u[1], u[0]])
        origin = rear.mean(0)
        span = (front.mean(0) - origin) @ v
        if span < 0.3 * width or abs((front.mean(0) - origin) @ u) > 0.09 * width:
            return
        rr, fr = [np.linalg.norm(p[1] - p[0]) * 0.5 for p in (rear, front)]
        first = report["first"]
        cols = g[0].mask[:, int((front.mean(0)[0] + origin[0]) / 2)]
        visible = np.flatnonzero(cols[first:bottom])
        if not len(visible):
            return
        stop = first + visible[-1] + 1
        if stop - first < 0.12 * width:
            return
        mid = first + (stop - first) // 3
        back_y = boundary(g[2], mid, stop, n - 1 - origin[0], width)
        # At high yaw the centre of the front crossbar can look past
        # the end of the rear one. Examine the band in which both overlap.
        center = 0.5 * (front.mean(0)[0] + origin[0])
        front_y = boundary(g[0], mid, stop, center, width)
        if back_y is None or front_y is None:
            return
        delta = back_y - front_y
        diameter = np.median(np.diff(base))
        if not 0.45 * diameter <= delta <= 1.9 * diameter:
            return
        if not exposed(g[0], center, width, front_y, stop):
            return
        x, z = np.ogrid[:n, :n]
        a = abs((x - origin[0]) * u[0] + (z - origin[1]) * u[1])
        b = (x - origin[0]) * v[0] + (z - origin[1]) * v[1]
        t = np.clip(b / span, 0, 1)
        radius = rr + (fr - rr) * t
        # Reserve an inset cross member at each end and the full side rails.
        inside = np.minimum.reduce(
            [radius - a - 0.65 * diameter, b - 0.265 * span, 0.80 * span - b]
        )
        # Restrict the lower apron to a band around its four supports.
        margin = 0.69 * diameter
        outline = np.minimum.reduce(
            [radius + margin - a, b + margin, span + margin - b]
        )
        outside = -outline
        limit = back_y - t * delta
        # Extend the exposed space behind the seat downward between
        # the two supports. Their feet must remain attached to the rails.
        gap = np.minimum(0.095 * span - b, rr - a - 1.1 * diameter)
        inside = np.maximum(
            inside, np.minimum(0.17 * span - b, radius - a - 0.65 * diameter)
        )
        # Both transverse rails are inset from the feet. Trim the
        # space beyond them, leaving longitudinal joints intact.
        outer_end = np.minimum(b - 0.87 * span, radius - a - 0.65 * diameter)
        inside = np.maximum.reduce([inside, outside, outer_end])
        trial = field.copy()
        layers = np.rot90(trial, -CYCLE.index(name), axes=(0, 2))[:, ::-1, :]
        for y in range(int(front_y) - 2, bottom):
            np.minimum(layers[:, y], np.maximum(-inside, limit - y), out=layers[:, y])
        for y in range(first, bottom):
            np.minimum(layers[:, y], -gap, out=layers[:, y])
        if compatible(field, trial):
            report["underframe"] = dict(
                inferred=True,
                rear_boundary=float(back_y),
                front_boundary=float(front_y),
                support_span=float(span),
            )
            field[:] = trial
        return

"""Experimental single-shadow measurement, independent of the clay solver."""

import numpy as np
from skimage.measure import marching_cubes

from ..inputs.images import prepare
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors


def infer(g, mask):
    """Estimate recess depth in pixels for a diffuse panel with a bevel and a cast shadow.

    The brightest point on a cylindrical side has response proportional to
    hypot(Lx, Lz), the flat face to Lz. The shadow spans depth * abs(Lx/Lz).
    Input is linear intensity with a constant ambient term.
    """
    if g.ndim != 2 or g.shape != mask.shape or not mask.any():
        raise ValueError("Expected a masked grayscale panel")
    # Estimate the x slope from the cylindrical outer bevel on a straight edge.
    y, x = np.where(mask)
    left, right = x.min(), x.max()
    mid = (y.min() + y.max()) // 2
    if (
        right - left < 80
        or mid < 15
        or mid + 15 > len(g)
        or not mask[mid - 15 : mid + 15, left : right + 1].all()
    ):
        raise ValueError("No continuous panel")
    row = np.median(g[mid - 15 : mid + 15], axis=0)[left : right + 1]
    if not np.isfinite(row).all():
        raise ValueError("Nonfinite intensity")
    if row[-10:].max() > row[:10].max():
        row = row[::-1]
    ambient = row[-10:].min()
    flat = np.median(row[10:17])
    peak = row[:10].max()
    if flat - ambient < 35 or peak - flat < 5 or np.ptp(row[10:17]) > 4:
        raise ValueError("Unreliable bevel")
    slope = np.sqrt(max(0, ((peak - ambient) / (flat - ambient)) ** 2 - 1))
    if slope < 0.25:
        raise ValueError("weak light")
    # First dark plateau followed by the exposed planar floor.
    dark = (
        np.flatnonzero(row[12 : len(row) // 2] < ambient + 0.2 * (flat - ambient)) + 12
    )
    if not len(dark):
        raise ValueError("no shadow")
    i = dark[0]
    lit = np.flatnonzero(row[i:] > ambient + 0.5 * (flat - ambient))
    if not len(lit):
        raise ValueError("No visible floor")
    j = i + lit[0]
    if (
        j >= len(row) // 2
        or abs(np.median(row[j + 1 : j + 4]) - flat) > 5
        or np.max(abs(row[i + 1 : j - 1] - ambient), initial=0) > 5
    ):
        raise ValueError("Missing constant shadow or exposed floor")
    if j - i < 4:
        raise ValueError("too short")
    return (j - i) / slope, slope, j - i


def response(g, mask, transfer):
    """Decode a shared response curve, then rescale the diffuse contrast.

    On opposite cylindrical bevels the two normalized signals are cos(t)
    plus or minus slope*sin(t). Their sum and difference recover a unit
    vector when both sides are lit. Use this as a heuristic, not calibration.
    """
    numeric = isinstance(transfer, (int, float)) and not isinstance(transfer, bool)
    if numeric and not 1 <= transfer <= 3:
        raise ValueError("Expected a power exponent between 1 and 3")
    if not numeric and transfer not in ("linear", "srgb", "gamma22", "auto"):
        raise ValueError("Unsupported transfer")
    if transfer == "linear":
        return g, dict(transfer="linear")
    a, b, c, d = bounds(mask)
    mid = (c + d) // 2
    if b - a < 80 or d - c < 30:
        raise ValueError("Small panel")
    row = np.median(g[mid - 13 : mid + 13, a:b], axis=0)
    pair = np.stack([row[:10], row[::-1][:10]])
    flat = np.median(row[10:17])
    ambient = row.min()
    if flat - ambient < 25 or np.max(pair) >= 254:
        raise ValueError("Weak or clipped bevel")
    meta = {}
    if transfer == "auto":
        active = (pair.min(0) > ambient + 3) & (pair.min(0) < flat - 3)
        if active.sum() < 2:
            raise ValueError("Insufficient paired bevel samples")
        losses = []
        for exponent in (1.0, 2.2):
            u = (pair**exponent - ambient**exponent) / (
                flat**exponent - ambient**exponent
            )
            slope2 = u.max() ** 2 - 1
            if slope2 < 0.05:
                raise ValueError("Weak bevel peak")
            x, y = u[:, active]
            error = ((x + y) / 2) ** 2 + ((x - y) / 2) ** 2 / slope2 - 1
            losses.append(float(np.mean(abs(error))))
        linear, encoded = losses
        if min(losses) > 0.055:
            raise ValueError("Inconsistent bevel")
        transfer = "linear" if encoded > max(0.020, 1.45 * linear) else "srgb"
        meta.update(linear_error=linear, encoded_error=encoded)

    def decode(x):
        x = x / 255.0
        if transfer == "srgb":
            return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        if numeric or transfer == "gamma22":
            return x ** (transfer if numeric else 2.2)
        return x

    gain = 115 / (decode(flat) - decode(ambient))
    return 55 + gain * (decode(g) - decode(ambient)), dict(transfer=transfer, **meta)


def fit(vs, intensity=None):
    v = vs[0]
    g = v.rgb.mean(2) if intensity is None else intensity
    depth, slope, width = infer(g, v.mask)
    yy, xx = np.where(v.mask)
    left, right = xx.min(), xx.max()
    mid = (yy.min() + yy.max()) // 2
    flip = g[mid, left : left + 10].max() < g[mid, right - 9 : right + 1].max()
    if flip:
        g = g[:, ::-1]
        left, right = 191 - right, 191 - left
    flat = np.median(g[mid - 12 : mid + 12, left + 10 : left + 17])
    row = np.median(g[mid - 12 : mid + 12], 0)
    section = np.flatnonzero(abs(row[left + 13 : right - 12] - flat) > 9) + left + 13
    a, b = section.min(), section.max() + 1
    ys = np.flatnonzero((abs(g[:, a + 6 : b - 6] - flat) > 7).mean(1) > 0.55)
    ys = ys[(ys > yy.min() + 10) & (ys < yy.max() - 10)]
    c, d = ys.min(), ys.max() + 1
    skip = a + width + (2 if intensity is None else 0)
    bright = np.flatnonzero(row[skip : b - 8] > flat + 10) + skip
    if not bright.size:
        raise ValueError("No illuminated divider")
    starts = [
        group.min() + 2
        for group in np.split(bright, np.flatnonzero(np.diff(bright) > 4) + 1)
    ]
    parts = []
    heights = []
    for x0, stop in zip(starts, starts[1:] + [b - 3], strict=True):
        shadow = np.flatnonzero(row[x0 + 4 : stop - 2] < flat - 85)
        if not len(shadow) or np.max(np.diff(shadow), initial=0) > 1:
            raise ValueError("Incomplete or overlapping shadows")
        k = x0 + 4 + shadow[0]
        x1 = k + 1
        end = k + np.flatnonzero(row[k:stop] > flat - 35)[0]
        h = (end - x1 + 3 * (1 + slope - np.hypot(1, slope))) / slope
        col = g[:, x0 : x0 + 3].max(1)
        support = np.flatnonzero(col[c + 4 : d - 4] > flat + 9) + c + 4
        if len(support) < 2 * (x1 - x0):
            col = g[:, x0 - 2 : x0 + 3].max(1)
            support = np.flatnonzero(col[c + 4 : d - 4] > flat + 9) + c + 4
        if not len(support):
            raise ValueError("Incomplete highlight")
        support = max(
            np.split(support, np.flatnonzero(np.diff(support) > 1) + 1), key=len
        )
        y0, y1 = support.min() + 2, support.max() + 2
        if not (
            a + 6 < x0 < x1 < b - 6
            and c + 4 < y0 < y1 < d - 4
            and 2 < h < depth - 0.5
            and y1 - y0 > 2 * (x1 - x0)
        ):
            raise ValueError("Inconsistent divider geometry")
        if flip:
            x0, x1 = 192 - x1, 192 - x0
        parts.append([x0, x1, y0, y1])
        heights.append(h)
    a, b, c, d = a + 2, b - 2, c + 2, d - 2
    if flip:
        a, b = 192 - b, 192 - a
    lip = np.median(96 - vs[-1].mask[::-1, a:b].argmax(0))
    return [a, b, c, d], parts, lip, depth, heights[0] if len(parts) == 1 else heights


def bounds(mask):
    y, x = np.where(mask)
    return np.array([x.min(), x.max() + 1, y.min(), y.max() + 1])


def body(vs):
    y, x = np.indices((192, 192)) + 0.5
    costs = np.zeros(65)
    for view in vs:
        a, b, c, d = bounds(view.mask)
        dx = np.maximum(a - x, x - b)
        dy = np.maximum(c - y, y - d)
        for i, r in enumerate(np.linspace(1, 17, 65)):
            pred = np.maximum(dx + r, 0) ** 2 + np.maximum(dy + r, 0) ** 2 < r * r
            costs[i] += np.count_nonzero(pred != view.mask)
    if costs.min() > 12:
        raise ValueError("Incomplete rounded shell")
    r = 1 + np.median(np.flatnonzero(costs == costs.min())) / 4
    a, b, c, d = bounds(vs[0].mask)
    _, _, e, f = bounds(vs[-1].mask)
    return [a - 96, b - 96, 96 - d, 96 - c, e - 96, f - 96], r


def rebuild(vs, box, parts, lip, depth, h, offset=2.19):
    limits, r = body(vs)
    a, b, c, d, e, f = limits
    step = 0.88
    origin = np.array([a, c, e]) - offset
    x, y, z = np.ogrid[
        origin[0] : b + 3 : step, origin[1] : d + 3 : step, origin[2] : f + 3 : step
    ]

    def rounded(limits, r):
        a, b, c, d, e, f = limits
        u, v, w = [
            np.maximum(lo - q, q - hi) + r
            for q, lo, hi in [(x, a, b), (y, c, d), (z, e, f)]
        ]
        return (
            np.sqrt(
                np.maximum(u, 0) ** 2 + np.maximum(v, 0) ** 2 + np.maximum(w, 0) ** 2
            )
            + np.minimum(np.maximum(np.maximum(u, v), w), 0)
            - r
        )

    def prism(rect, low, high, r):
        a, b, c, d = rect
        return rounded([a - 96, b - 96, 96 - d, 96 - c, low, high], r)

    floor = lip - depth
    if floor - e < 5:
        raise ValueError("Thin back")
    field = np.maximum(rounded(limits, r), -prism(box, floor, lip + 8, 3.5))
    for rect, height in zip(parts, np.atleast_1d(h), strict=True):
        field = np.minimum(field, prism(rect, floor - 4, floor + height, 3))
    v, faces, *_ = marching_cubes(-field, 0, allow_degenerate=False)
    v = (v * step + origin) / 96
    p, q, s = v[faces.T]
    if (p * np.cross(q, s)).sum() < 0:
        faces = faces[:, ::-1].copy()
    return Mesh(v, faces)


def reconstruct_panel(images, *, transfer="linear"):
    """Experimental five-view fit for a rounded rectangular shell with vertical ribs.

    transfer="linear" preserves the original linear-intensity solver. Use
    "srgb" or a power exponent from 1.0 to 3.0 for known inputs. Numeric
    1.0 normalizes contrast even for linear input. "auto" heuristically
    chooses between linear and sRGB. The decoded modes normalize contrast.
    Requires aligned 192 px orthographic RGBA with grayscale intensities,
    uniform diffuse material and a directional cast shadow in the front view.
    Raises ValueError when the evidence is insufficient. No general fallback.
    """
    order = ("front", "left", "back", "right", "top")
    if set(images) != set(order):
        raise ValueError("Expected five orthographic views")
    vs = prepare({k: images[k] for k in order}, 192, aligned=True)
    intensity, meta = response(vs[0].rgb.mean(2), vs[0].mask, transfer)
    try:
        box, parts, lip, depth, height = fit(
            vs, None if transfer == "linear" else intensity
        )
    except IndexError as exc:
        raise ValueError("No isolated divider shadow") from exc
    # Move the sampling lattice off nearly coincident isosurface vertices.
    # Recheck masks and float32 geometry on every attempt.
    for offset in (2.19, 2.437, 2.71):
        m = rebuild(vs, box, parts, lip, depth, height, offset)
        m = Mesh(m.vertices.astype("f").astype(float), m.faces.astype(np.int64))
        if any(mask.any() for mask in errors(m, vs)):
            raise ValueError("Shell silhouette mismatch")
        bad, info = conflicts(m.vertices, m.faces)
        if not bad.size:
            break
        if not info["tiny"]:
            raise ValueError("Self-intersecting surface")
    else:
        raise ValueError("Degenerate triangles during extraction")
    return m, dict(
        **meta,
        sampling_offset=offset,
        depth=float(depth),
        heights=np.atleast_1d(height).tolist(),
        box=list(map(int, box)),
        dividers=np.asarray(parts, int).tolist(),
    )

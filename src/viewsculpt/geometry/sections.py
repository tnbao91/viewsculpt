"""Solid stacks from matching runs in paired orthographic projections."""

import numpy as np
import trimesh

from ..fusion.multiview import topology
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors


def spans(row):
    return np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)


def uniform(rgb):
    return np.ptp(rgb.astype(float).reshape(-1, 3), axis=0).max() <= 3


def piecewise(front, side):
    n = len(front.mask)
    occupied = front.mask.any(1)
    if not np.array_equal(occupied, side.mask.any(1)) or len(spans(occupied)) != 1:
        raise ValueError("Unmatched heights")
    start, end = spans(occupied)[0]
    a, b = front.mask, side.mask
    change = np.any(a[1:] != a[:-1], 1) | np.any(b[1:] != b[:-1], 1)
    bounds = np.r_[start, np.flatnonzero(change[start : end - 1]) + start + 1, end]
    layers = []
    i = 0
    while i < len(bounds) - 1:
        lo, hi = bounds[i : i + 2]
        if hi - lo < 3:
            # A circular end profile must agree with a constant perpendicular span.
            j = i + 1
            while j < len(bounds) - 1 and np.array_equal(b[lo], b[bounds[j]]):
                j += 1
            stop = bounds[j]
            ys, xs = np.where(a[lo:stop])
            w = xs.max() + 1 - xs.min()
            h = stop - lo
            if min(w, h) < 18 or abs(w - h) > 1 or len(spans(b[lo])) != 1:
                raise ValueError("Unresolved section")
            cx = (xs.max() + xs.min() + 1) * 0.5
            cy = (lo + stop) * 0.5
            d = np.hypot(
                np.arange(n)[None, :] + 0.5 - cx,
                np.arange(lo, stop)[:, None] + 0.5 - cy,
            )
            radius = (w + h) / 4
            if np.count_nonzero((d < radius) ^ a[lo:stop]) > max(4, radius * 1.2):
                raise ValueError("Non-circular section")
            if not uniform(front.rgb[lo:stop][a[lo:stop]]):
                raise ValueError("Detail on disk")
            z0, z1 = spans(b[lo])[0]
            color = side.rgb[lo:stop, z0:z1].astype(float)
            if np.ptp(color, axis=1).max() > 4 or np.ptp(color[:, :, 0]) < 12:
                raise ValueError("Unconfirmed curved surface")
            layers.append(("disk", lo, stop, cx - radius, cx + radius, z0, z1))
            i = j
            continue
        X, Z = spans(a[lo]), spans(b[lo])
        if min(len(X), len(Z)) != 1 or max(len(X), len(Z)) > 12:
            raise ValueError("Ambiguous component pairing")
        for x0, x1 in X:
            for z0, z1 in Z:
                u = front.rgb[lo:hi, x0:x1].astype(float)
                v = side.rgb[lo:hi, z0:z1].astype(float)
                if uniform(u) and uniform(v):
                    kind = "block"
                elif (
                    x1 - x0 == z1 - z0
                    and x1 - x0 >= 3
                    and np.ptp(u, axis=0).max() <= 3
                    and np.ptp(v, axis=0).max() <= 3
                    and min(np.ptp(u), np.ptp(v)) > 12
                    and np.max(np.abs(u.mean(0) - v.mean(0))) < 4
                    and np.ptp(u.mean(2)) > 12
                ):
                    kind = "post"
                else:
                    raise ValueError("Unexplained shading")
                layers.append((kind, lo, hi, x0, x1, z0, z1))
        i += 1
    return layers


def segments(layer, mask):
    # Search polygon resolutions against the observed circumference, not an asset ID.
    _, lo, hi, x0, x1, _, _ = layer
    cx, cy = (x0 + x1) / 2, (lo + hi) / 2
    r = (x1 - x0) / 2
    x, y = np.meshgrid(
        np.arange(mask.shape[1]) + 0.5 - cx, np.arange(lo, hi) + 0.5 - cy
    )
    dist = np.hypot(x, y)
    edge = np.abs(dist - r) < max(2, r * 0.03)
    angle = np.arctan2(y[edge], x[edge])

    def mismatch(count):
        step = 2 * np.pi / count
        projected = dist[edge] * np.cos(angle % step - step / 2)
        return np.sum((projected <= r * np.cos(step / 2)) != mask[lo:hi][edge])

    return min(range(16, 129, 4), key=lambda k: (mismatch(k), abs(k - 64)))


def solid(layers, n, count):
    pieces = []
    for kind, lo, hi, x0, x1, z0, z1 in layers:
        x, z = (x0 + x1 - n) / 2, (z0 + z1 - n) / 2
        y = (n - lo - hi) / 2
        if kind == "disk":
            m = trimesh.creation.cylinder(
                radius=(x1 - x0) / 2, height=z1 - z0, sections=count
            )
            m.apply_translation([x, y, z])
        elif kind == "post":
            r = (x1 - x0) / 2
            # Extend into the rounded body to create an actual joint.
            a, b = lo, hi
            for shape, low, h, *_ in layers:
                if shape == "disk":
                    if low == hi:
                        b += r
                    if h == lo:
                        a -= r
            m = trimesh.creation.cylinder(
                radius=r, segment=[[x, n / 2 - b, z], [x, n / 2 - a, z]], sections=count
            )
        else:
            m = trimesh.creation.box(extents=[x1 - x0, hi - lo, z1 - z0])
            m.apply_translation([x, y, z])
        pieces.append(m)
    return trimesh.boolean.union(pieces, engine="manifold")


def inset(m):
    """Keep welded corners but isolate shading across sharp edges."""
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    triangles = v[f]
    center = triangles.mean(1, keepdims=True)
    delta = center - triangles
    inner = triangles + delta * np.minimum(
        0.25, 0.1 / np.maximum(1e-9, np.linalg.norm(delta, axis=2, keepdims=True))
    )
    ids = np.arange(f.size).reshape(-1, 3) + len(v)
    faces = [ids]
    for i in range(3):
        j = (i + 1) % 3
        faces.extend(
            [np.c_[f[:, i], f[:, j], ids[:, j]], np.c_[f[:, i], ids[:, j], ids[:, i]]]
        )
    return np.vstack([v, inner.reshape(-1, 3)]), np.vstack(faces)


def proposal(views):
    vs = {v.name: v for v in views}
    front, side = vs["front"], vs["left"]
    n = len(front.mask)
    for a, b in [(front, vs["back"]), (side, vs["right"])]:
        if not np.array_equal(a.mask, b.mask[:, ::-1]):
            raise ValueError("Opposing contours differ")
    layers = piecewise(front, side)
    if len(layers) > 24 or (len(layers) == 1 and layers[0][0] == "block"):
        raise ValueError("Unsupported layer count")
    kinds = [q[0] for q in layers]
    count = 64
    if set(kinds) == {"block"}:
        if any(not uniform(v.rgb[v.mask]) for v in views):
            raise ValueError("Other views contain detail")
    elif kinds in (["disk", "post"], ["post", "disk"], ["disk"]):
        disk = layers[kinds.index("disk")]
        count = segments(disk, front.mask)
        top = vs["top"]
        z, x = np.where(top.mask)
        outside = np.ones_like(z, bool)
        if "post" in kinds:
            post = layers[kinds.index("post")]
            if (
                abs(sum(disk[3:5]) - sum(post[3:5])) > 1
                or post[4] - post[3] > (disk[4] - disk[3]) * 0.25
            ):
                raise ValueError("Ambiguous joint")
            outside = (x < post[3]) | (x >= post[4]) | (z < post[5]) | (z >= post[6])
        # Cylinder shading must be invariant along the axial direction.
        for col in np.unique(x[outside]):
            if not uniform(top.rgb[z[outside & (x == col)], col]):
                raise ValueError("Unexplained top detail")
        if [item[0] for item in piecewise(vs["back"], vs["right"])] != kinds:
            raise ValueError("Conflicting back detail")
    else:
        raise ValueError("Unsupported attachment")
    body = solid(layers, n, count)
    v, f = inset(body)
    v = (v * 2 / n).astype("f").astype(float)
    if topology(v, f) != (1, 0) or len(conflicts(v, f)[0]):
        raise ValueError("Invalid section topology")
    m = Mesh(v, f)
    misses = [int(a.sum()) for a in errors(m, views)]
    if max(misses) > (0 if "disk" not in kinds else 0.6 * (disk[4] - disk[3])):
        raise ValueError("Cross-view disagreement")
    return m, dict(
        selected=True,
        parts=kinds,
        mask_errors=misses,
        segments=count if "disk" in kinds else None,
        shared_span=len({item[1] for item in layers}) < len(layers),
    )


def finish(m, views):
    if any(v.rgb is None or not v.mask.any() for v in views):
        return m, dict(selected=False, reason="Missing color evidence")
    from .matching import resolve

    try:
        return resolve(m, views)
    except (ValueError, ImportError):
        pass
    try:
        trial, report = proposal(views)
        before = [int(a.sum()) for a in errors(m, views)]
        if any(a > b for a, b in zip(report["mask_errors"], before)) or sum(
            before
        ) <= sum(report["mask_errors"]):
            raise ValueError("No strict silhouette improvement")
        if topology(m.vertices, m.faces) != (1, 0):
            raise ValueError("Preserve input topology")
        report["before"] = before
        return trial, report
    except (ValueError, ImportError) as exc:
        return m, dict(selected=False, reason=str(exc)[:180])

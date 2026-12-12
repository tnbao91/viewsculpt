"""Infer a straight-walled recess from opposing calibrated shadow observations."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import approximate_polygon, find_contours

from ..fusion.multiview import topology
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors


def exits(region, slope):
    """For every floor sample, find the first height at which a ray exits."""
    n = len(region)
    xstep, ystep = np.abs(slope)
    u, v = np.sign(slope).astype(int)
    events = np.unique(
        np.concatenate(
            [(np.arange(n) + 0.5) / step for step in (xstep, ystep) if step > 0]
        )
    )
    y, x = np.where(region)
    depth = np.full_like(region, np.inf, dtype=float)
    for t in events:
        if not len(x):
            break
        i = x + u * int(np.floor(t * xstep + 0.50000001))
        j = y + v * int(np.floor(t * ystep + 0.50000001))
        good = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        good[good] &= region[j[good], i[good]]
        depth[y[~good], x[~good]] = t
        x, y = x[good], y[good]
    return depth[region]


def fit(a, b, mask, slope):
    """Fit a shared height to both visibility maps, including lit samples."""

    def dark(img):
        peak = np.percentile(img[mask], 95)
        if peak < 32:
            raise ValueError("Insufficient exposure")
        return (img < 0.62 * peak) & mask

    left, right = dark(a), dark(b)
    if min((left & ~right).sum(), (right & ~left).sum()) < 12:
        raise ValueError("No moving shadow in both directions")
    filled = nd.binary_fill_holes(left | right)
    components, _ = nd.label(filled, np.ones((3, 3)))
    interior = nd.binary_erosion(mask, iterations=2)
    results = []
    # Bound work for noisy, uncalibrated inputs.
    counts = np.bincount(components.ravel())
    for idx in (np.flatnonzero(counts[1:] >= 48) + 1)[:32]:
        opening = components == idx
        if np.any(opening & ~interior):
            continue
        # The shadow may leak at a re-entrant corner. Recover interior rays
        # bracketed by shadow on both axes and validate both predicted maps.
        inside = (
            np.maximum.accumulate(opening, axis=0)
            & np.maximum.accumulate(opening[::-1], axis=0)[::-1]
        )
        horizontal = (
            np.maximum.accumulate(opening, axis=1)
            & np.maximum.accumulate(opening[:, ::-1], axis=1)[:, ::-1]
        )
        opening = nd.binary_closing(inside & horizontal, structure=np.ones((3, 3)))
        if np.any(opening & ~interior):
            continue
        labels = np.r_[left[opening], right[opening]]
        if (
            min(
                np.count_nonzero(opening & left & ~right),
                np.count_nonzero(opening & right & ~left),
            )
            < 12
        ):
            continue
        steps = np.r_[exits(opening, slope), exits(opening, -slope)]
        edges, inv = np.unique(np.round(steps, 8), return_inverse=True)
        # Crossing a threshold adds a mismatch for lit pixels, removes one for dark.
        loss = labels.sum() + np.cumsum(
            np.bincount(inv, weights=1 - 2 * labels.astype(float))
        )
        best = np.flatnonzero(loss == loss.min())
        if best[-1] + 1 >= len(edges):
            continue
        low, high = edges[best[0]], edges[best[-1] + 1]
        depth = (low + high) * 0.5
        if not np.isfinite(depth) or high - low > max(4, depth * 0.18):
            continue
        predicted = steps < depth
        iou = float((predicted & labels).sum() / max(1, (predicted | labels).sum()))
        if iou < 0.91:
            continue
        results.append(
            (
                opening,
                dict(
                    depth=float(depth),
                    interval=[float(low), float(high)],
                    iou=iou,
                    pixels=int(opening.sum()),
                ),
            )
        )
    if len(results) != 1:
        raise ValueError("Expected one isolated, consistent shadow pair")
    return results[0]


def polygon(region):
    y, x = np.where(region)
    left, r, t, b = x.min(), x.max() + 1, y.min(), y.max() + 1
    if len(x) == (r - left) * (b - t):
        return np.array([[left, t], [left, b], [r, b], [r, t]], float)
    contour = max(find_contours(region.astype(float), 0.5), key=len)
    return approximate_polygon(contour, 0.65)[:-1, ::-1] + 0.5


def carve(m, view, opening, depth):
    import manifold3d as md

    n = len(opening)
    z = m.render(view.name, n)[0]
    band = nd.binary_dilation(opening, iterations=4) & ~opening & np.isfinite(z)
    if band.sum() < 12 or np.ptp(np.percentile(z[band], [10, 90])) > 4:
        raise ValueError("No planar rim")
    face = np.rint(np.percentile(z[band], 85))
    floor = face - depth
    if floor <= np.min(m.vertices @ view.R[2]) * n / 2 + 0.5:
        raise ValueError("Depth exceeds available thickness")
    xy = (polygon(opening) - n / 2) * [1, -1]
    # CrossSection uses positive winding. Image rows point down.
    if np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1)) < 0:
        xy = xy[::-1].copy()
    cutter = (
        md.CrossSection([xy])
        .extrude(float(z.max() + 2 - floor))
        .translate((0.0, 0.0, float(floor)))
        .to_mesh()
    )
    v = np.asarray(cutter.vert_properties, dtype=float) @ view.R * 2 / n
    tool = trimesh.Trimesh(v, cutter.tri_verts, process=False)
    trial = trimesh.boolean.difference(
        [trimesh.Trimesh(m.vertices, m.faces, process=False), tool], engine="manifold"
    )
    x = np.array(trial.vertices, dtype="f").astype(float)
    f = np.asarray(trial.faces)
    if (
        not trial.is_volume
        or topology(x, f) != topology(m.vertices, m.faces)
        or len(conflicts(x, f)[0])
    ):
        raise ValueError("Invalid cut topology")
    cand = Mesh(x, f)
    actual = cand.render(view.name, n)[0][opening]
    if np.mean(np.abs(actual - floor) < 0.7) < 0.9:
        raise ValueError("Incomplete floor")
    return cand, float(face)


def housing(vs, view):
    """Use a simple exterior only if all camera contours agree."""
    n = len(view.mask)
    lower = np.full(3, -np.inf)
    upper = -lower
    cylinder = False
    for q in vs:
        y, x = np.where(q.mask)
        if len(y) != (1 + np.ptp(y)) * (1 + np.ptp(x)):
            if abs(q.R[2] @ view.R[2]) != 1 or np.ptp(y) != np.ptp(x):
                return
            i, j = np.indices(q.mask.shape)
            disk = (i - (y.max() + y.min()) / 2) ** 2 + (
                j - (x.max() + x.min()) / 2
            ) ** 2 <= ((np.ptp(y) + 1) / 2) ** 2
            if np.mean(disk ^ q.mask) > 0.005:
                return
            cylinder = True
        if q is not view:
            rgb = q.rgb[q.mask].astype(float)
            if np.max(np.ptp(np.percentile(rgb, [1, 99], axis=0), axis=0)) > 10:
                return
        for axis, indices in zip(q.R[:2], (x + 0.5 - n / 2, n / 2 - y - 0.5)):
            k = np.argmax(abs(axis))
            values = indices * axis[k]
            lo, hi = values.min() - 0.5, values.max() + 0.5
            if np.isfinite(lower[k]) and (lower[k] != lo or upper[k] != hi):
                return
            lower[k], upper[k] = lo, hi
    if not np.isfinite(lower).all():
        return
    # Narrow chamfers isolate the main face normals while keeping welded edges.
    half = (upper - lower) / 2
    if half.min() < 3:
        return
    if cylinder:
        import manifold3d as md

        height = half[np.argmax(abs(view.R[2]))]
        contour = max(find_contours(view.mask.astype(float), 0.5), key=len)
        xy = (approximate_polygon(contour, 0.32)[:-1, ::-1] + 0.5 - n / 2) * [1, -1]
        body = md.CrossSection([xy[::-1].copy()]).extrude(float(height * 2)).to_mesh()
        v = (np.asarray(body.vert_properties, dtype=float) - [0, 0, height]) @ view.R
        v += view.R[2] * ((upper + lower) @ view.R[2]) * 0.5
        return Mesh(v * 2 / n, np.asarray(body.tri_verts))
    signs = trimesh.creation.box().vertices * 2
    points = np.vstack([signs * (half - 0.12 + 0.12 * axis) for axis in np.eye(3)])
    box = trimesh.convex.convex_hull((points + (upper + lower) / 2) * 2 / n)
    return Mesh(box.vertices, box.faces)


def observations(views, lights, opposite):
    from ..inputs.images import prepare

    if not isinstance(lights, (tuple, list)) or len(lights) != 3:
        raise ValueError("shadow_lights requires (view, dx, dy)")
    name, dx, dy = lights
    v = next((q for q in views if q.name == name), None)
    if v is None:
        raise ValueError("Missing calibrated shadow view")
    slope = np.array([dx, dy], float)
    if (
        slope.shape != (2,)
        or not np.isfinite(slope).all()
        or not 0.01 <= np.linalg.norm(slope) <= 10
    ):
        raise ValueError("Invalid shadow slope")
    if opposite is None:
        return v, slope, v.rgb[:, :, 0], v.rgb[:, :, 2]
    other = prepare({"front": opposite}, len(v.mask), aligned=True)[0]
    if not np.array_equal(other.mask, v.mask):
        raise ValueError("Shadow masks must match")
    return v, slope, v.rgb.mean(2), other.rgb.mean(2)


def apply(m, views, data):
    view, slope, a, b = data
    info = dict(selected=False, view=view.name, slope=slope.tolist())
    try:
        opening, stats = fit(a, b, view.mask, slope)
        info.update(stats)
        base = housing(views, view)
        if base is not None:
            # Keep unrelated shape detail, even if the silhouette is rectangular.
            for q in views:
                prev = m.render(q.name, len(q.mask))[0]
                target = base.render(q.name, len(q.mask))[0]
                valid = np.isfinite(prev) & np.isfinite(target)
                if q is view:
                    valid &= ~nd.binary_dilation(opening, iterations=5)
                valid &= nd.binary_erosion(q.mask, iterations=4)
                if (
                    not np.any(valid)
                    or np.mean(abs(prev[valid] - target[valid]) > 4) > 0.03
                ):
                    base = None
                    break
        if base is not None and topology(m.vertices, m.faces) == (1, 0):
            info["exterior"] = "extrusion" if len(base.vertices) > 30 else "box"
        else:
            base = m
        result, face = carve(base, view, opening, stats["depth"])
        old = errors(m, views)
        new = errors(result, views)
        if any((x & ~y).any() for x, y in zip(new, old)):
            raise ValueError("Shadow cut introduced silhouette errors")
        info.update(selected=True, rim=face, mask_errors=[int(x.sum()) for x in new])
        return result, info
    except (ValueError, RuntimeError, ImportError, np.linalg.LinAlgError) as exc:
        info["reason"] = str(exc)[:160]
        return m, info

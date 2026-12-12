"""Restore coordinate planes anchored by linear contour segments in two projections."""

import numpy as np
from scipy import ndimage as nd

from ..geometry.contour import errors, lock
from ..geometry.grip import preserve
from ..mesh import Mesh, normals
from ..mesh.surface import guard


def supported(views, ax, sign):
    # Long linear segments in two orthogonal silhouettes vote on a face.
    n = len(views[0].mask)
    found = {}
    for v in views:
        for j in (0, 1):
            if not v.R[j, ax]:
                continue
            direction = v.R[j, ax] * sign * (-1 if j == 1 else 1)
            other = np.argmax(abs(v.R[1 - j]))
            mask = v.mask if j == 0 else v.mask.T
            if direction < 0:
                mask = mask[:, ::-1]
            if v.R[1 - j, other] * (-1 if j == 0 else 1) < 0:
                mask = mask[::-1]
            edge = mask & ~np.pad(mask[:, 1:], ((0, 0), (0, 1)))
            for col in np.flatnonzero(edge.sum(0) >= 14):
                bounds = np.flatnonzero(
                    np.diff(np.r_[False, edge[:, col], False])
                ).reshape(-1, 2)
                for a, b in bounds:
                    if b - a >= 14:
                        found.setdefault((col + 1 - n / 2) * sign, {}).setdefault(
                            other, []
                        ).append((a - n / 2, b - n / 2))
    for pos, support in found.items():
        if len(support) == 2:
            # Count overlapping runs from opposite cameras only once.
            merged = {}
            for key, segments in support.items():
                intervals = []
                for lo, hi in sorted(segments):
                    if intervals and lo <= intervals[-1][1]:
                        intervals[-1] = (intervals[-1][0], max(hi, intervals[-1][1]))
                    else:
                        intervals.append((lo, hi))
                merged[key] = intervals
            yield pos, merged


def proposals(views):
    choices = {}
    for ax in range(3):
        for sign in [-1, 1]:
            opts = []
            for pos, support in supported(views, ax, sign):
                score = np.prod(
                    [sum(b - a for a, b in set(spans)) for spans in support.values()]
                )
                opts.append((score, pos, support))
            if not opts:
                return
            choices[ax, sign] = max(opts, key=lambda x: x[0])
    bounds = np.array([[choices[i, s][1] for s in [-1, 1]] for i in range(3)])
    lengths = np.diff(bounds).ravel()
    if lengths.min() < 14:
        return
    cover = []
    for _, _, spans in choices.values():
        cover.append(
            [
                sum(
                    max(0, min(b, bounds[k, 1]) - max(a, bounds[k, 0]))
                    for a, b in set(parts)
                )
                / lengths[k]
                for k, parts in spans.items()
            ]
        )
    return bounds, np.array(cover), choices


def preserve_markings(views, ax, sign, bounds, v):
    """Conservatively retain relief inside a color or shading boundary."""
    for q in views:
        if q.R[2, ax] != sign or q.rgb is None:
            continue
        n = len(q.mask)
        j, i = np.indices(q.mask.shape)
        inside = q.mask.copy()
        for k, coord in enumerate((i - (n - 1) / 2, (n - 1) / 2 - j)):
            axis = np.argmax(abs(q.R[k]))
            a, b = bounds[axis]
            coord = coord * q.R[k, axis]
            inside &= (coord > a + 1) & (coord < b - 1)
        if not inside.any():
            return 0.0
        rgb = q.rgb.astype(float)
        grey = np.max(np.abs(rgb - np.median(rgb[inside], axis=0)), axis=2)
        marked = (grey > 4) & inside
        marked = nd.binary_fill_holes(nd.binary_closing(marked, iterations=2))
        if not marked.any():
            return 1.0
        x, y = (v @ q.R[:2].T).T
        dist = nd.distance_transform_edt(~marked)
        return np.clip(
            (nd.map_coordinates(dist, [(n - 1) / 2 - y, x + (n - 1) / 2], order=1) - 1)
            / 2,
            0,
            1,
        )
    return 1.0


def planes(m, views):
    detected = proposals(views)
    if detected is None:
        return m, []
    bounds, coverage, choices = detected
    # Allow an occluded face, but do not treat a lone rim as a solid block.
    if np.count_nonzero(coverage.min(1) >= 0.75) < 5 or coverage.mean() < 0.81:
        return m, []
    n = len(views[0].mask)
    v = m.vertices * (n / 2)
    f = m.faces
    g = normals(v, f)
    target = v.copy()
    info = []
    for ax in range(3):
        for side, sign in enumerate([-1, 1]):
            if coverage[ax * 2 + side].min() < 0.75:
                continue
            pos = bounds[ax, side]
            dist = abs(v[:, ax] - pos)
            gate = np.ones(len(v))
            for k, (a, b) in enumerate(bounds):
                if k != ax:
                    # Preserve a rounded transition where plane support ends early.
                    spans = choices[ax, sign][2][k]
                    low = min(lo for lo, hi in spans)
                    high = max(hi for lo, hi in spans)
                    if low > a + 1:
                        a = low + 1
                    if high < b - 1:
                        b = high - 1
                    gate = np.minimum(
                        gate, np.clip(np.minimum(v[:, k] - a, b - v[:, k]) + 1.5, 0, 1)
                    )
            gate *= np.clip((4.5 - dist) / 2, 0, 1) * np.clip(
                (sign * g[:, ax] - 0.48) * 3, 0, 1
            )
            gate *= preserve_markings(views, ax, sign, bounds, v)
            if np.sum(gate) < 80:
                continue
            info.append((ax, float(pos), int(gate.sum())))
            target[:, ax] += gate * (pos - v[:, ax])
    # The underside lacks a camera. Do not alter it in isolation when all
    # visible faces were excluded by their shading or missing support.
    if not info or (len(info) == 1 and info[0][:2] == (1, float(bounds[1, 0]))):
        return m, []
    trial = preserve(v, target, f, np.any(v != target, axis=1))
    b = lock(m, Mesh(trial * 2 / n, f), views, passes=5)
    x, _ = guard(m.vertices, b.vertices, f)
    b = Mesh(x, f)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite vertices")
    if any((a & ~old).any() for a, old in zip(errors(b, views), errors(m, views))):
        return m, []
    return b, info


def finish(result, views, n):
    v, f, history, extra = result
    report = extra["multiview"]
    if report.get("selected") not in ("standard", "joint"):
        return result
    try:
        m = Mesh((v * 2 / n).astype("f").astype(float), f)
        b, info = planes(m, views)
        if not info:
            return result

        def normal(x):
            a, c, d = x[f.T]
            return np.cross(c - a, d - a)

        g = normal(m.vertices)
        if np.any(
            np.sum(g * normal(b.vertices), axis=1) < 0.05 * np.sum(g * g, axis=1)
        ):
            raise ValueError("Unstable planar faces")
        report["planes"] = dict(faces=info, before=report["mask_errors"])
        report["mask_errors"] = [int(x.sum()) for x in errors(b, views)]
        return b.vertices * (n / 2), f, history, extra
    except (ValueError, np.linalg.LinAlgError) as exc:
        report["plane_error"] = str(exc)[:140]
        return result

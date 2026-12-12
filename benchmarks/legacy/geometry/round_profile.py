"""Fit a rotated solid with rounded edges to two orthographic profiles."""

import numpy as np
import trimesh
from scipy import ndimage as nd
from scipy.optimize import least_squares

from ..mesh import Mesh, rotation
from ..refinement.face_detail import opening, print_patch, recess
from ..refinement.stereo_relief import Raised, raised


def matrix(yaw, pitch):
    c, s = np.cos(pitch), np.sin(pitch)
    return rotation(np.rad2deg(yaw)) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def outline(mask, cut):
    a = mask.copy()
    a[cut:] = False
    row, col = np.nonzero(a)
    if not len(row):
        raise ValueError("Empty")
    center = (len(a) - 1) / 2
    p = np.c_[col - center, center - row]
    phase = np.arange(128) * np.pi / 64
    d = np.stack([np.cos(phase), np.sin(phase)], 1)
    edge = a & ~nd.binary_erosion(a)
    y, x = np.nonzero(edge)
    return (
        p.min(0),
        p.max(0),
        d,
        (np.c_[x - center, center - y] @ d.T).max(0)
        + 0.20
        + 0.30 * (np.cos(2 * phase) ** 12),
    )


def fit(front, side, cut, slope, top=None):
    frames = [outline(q.mask, cut) for q in (front, side)]
    cameras = [front, side]
    if top is not None:
        cameras.append(top)
        frames.append(outline(top.mask, len(top.mask)))
    # The support of a box dilated by a sphere is the sum of their supports.
    directions = np.vstack([d @ v.R[:2] for v, (_, _, d, _) in zip(cameras, frames)])
    observed = np.concatenate([s[-1] for s in frames])
    a, b = [(u + v) / 2 for u, v, *_ in frames[:2]]
    w, h = frames[0][1] - frames[0][0] + 1
    depth = frames[1][1][0] - frames[1][0][0] + 1
    angle = np.arctan(slope)
    n = len(front.mask)

    def fun(p):
        B = matrix(*p[7:])
        return np.r_[
            directions @ p[:3] + abs(directions @ B) @ p[3:6] + p[6] - observed,
            (p[7] - angle) * n * 0.12,
        ]

    start = [
        a[0],
        a[1],
        b[0],
        w * 0.44,
        h * 0.36,
        max(1, depth * 0.35 - w * abs(slope) * 0.3),
        5,
        angle,
        0,
    ]
    lo = [-n] * 3 + [0.3, 0.3, 0.3, 0.35, angle - 0.08, -0.53]
    hi = [n] * 6 + [n * 0.15, angle + 0.08, 0.53]
    best = None
    for pitch in [-0.15, 0.15, 0]:
        start[-1] = pitch
        res = least_squares(
            fun, start, bounds=(lo, hi), max_nfev=60, loss="soft_l1", f_scale=0.45
        )
        if best is None or res.cost < best.cost:
            best = res
    return best.x, np.mean(abs(best.fun[:-1]))


def snap(p, views, cut, whole, hidden=None):
    # Keep the inner boundary on the solid and the outer boundary outside.
    # Explicit projected edge normals are essential for long straight runs.
    data = []
    for v in views[:2] + [views[-1]]:
        mask = v.mask.copy()
        if v.name != "top":
            mask[cut:] = False
        y, x = np.nonzero(nd.binary_dilation(mask) ^ nd.binary_erosion(mask))
        mid = (len(mask) - 1) / 2
        if v.name == "top" and hidden is not None:
            use = ~nd.binary_dilation(hidden, iterations=2)[y, x]
            if use.sum() < len(mask):
                return p
            x, y = x[use], y[use]
        if v.name == "top" and not whole:
            # Only silhouette near the exposed ends can be attributed to
            # the upper part when the lower assembly occludes its center.
            yy, xx = np.where(views[0].mask[:cut])
            high = xx.max()
            low = xx.min()
            rim = (x < low + 0.18 * (high - low)) | (x > high - 0.18 * (high - low))
            if not (rim & mask[y, x]).any():
                continue
            uv = np.c_[x - mid, mid - y]
            D = np.arange(180) * np.pi / 90
            U = np.c_[np.cos(D), np.sin(D)]
            r = v.R[:2]
            dist = (
                (uv - r @ p[:3]) @ U.T - (abs(U @ r @ matrix(*p[7:])) @ p[3:6] + p[6])
            ).max(1)
            if (abs(dist[rim]) < 2).mean() < 0.82:
                continue
            use = rim & (abs(dist) < 2)
            y, x = y[use], x[use]
        data.append((v.R[:2], np.c_[x - mid, mid - y], np.where(mask[y, x], 1.0, -1.0)))
    phase = np.arange(96) * np.pi / 48
    unit = np.stack([np.cos(phase), np.sin(phase)], 1)

    def fun(q):
        B = matrix(*q[7:])
        result = []
        for R, xy, sign in data:
            projected = R @ B
            outward = projected[::-1].T * [1, -1]
            norm = np.linalg.norm(outward, axis=1)
            outward = outward[norm > 1e-7] / norm[norm > 1e-7, None]
            directions = np.vstack([unit, outward, -outward])
            h = directions @ (R @ q[:3]) + abs(directions @ projected) @ q[3:6] + q[6]
            dist = (xy @ directions.T - h).max(1)
            result.append(np.maximum(0, dist * sign + 0.03))
        return np.concatenate([*result, (q - p) * 0.06])

    slack = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5, 1.5, 0.018, 0.035])
    return least_squares(
        fun,
        p,
        bounds=(
            np.maximum(p - slack, [-np.inf] * 3 + [0.25] * 4 + [-1, -1]),
            p + slack,
        ),
        max_nfev=12,
        loss="soft_l1",
        f_scale=0.08,
    ).x


def solid(p):
    pts = trimesh.creation.box(p[3:6] * 2).vertices
    sphere = trimesh.creation.icosphere(3, p[6])
    obj = trimesh.convex.convex_hull((pts[:, None, :] + sphere.vertices).reshape(-1, 3))
    obj.vertices = obj.vertices @ matrix(*p[7:]).T + p[:3]
    return obj


def extract(p, offset=0.0, tool=None):
    from skimage.measure import marching_cubes

    B = matrix(*p[7:])
    extent = abs(B) @ p[3:6] + p[6] + 3
    if isinstance(tool, Raised):
        extent = np.maximum(extent, abs(B @ tool.center) + abs(B) @ tool.half + 3)
    size = np.ceil(extent).astype(int)
    if np.prod(2 * size + 1) > 2800000:
        raise ValueError("Too large")
    points = (
        np.indices(2 * size + 1, dtype=np.float32).reshape(3, -1).T - size
    ).astype("f")
    q = abs((points + offset) @ B.astype("f")) - p[3:6]
    d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - p[6]
    if tool is not None:
        center, half = tool
        wall = abs((points + offset) @ B.astype("f") - center.astype("f")) - half
        if isinstance(tool, Raised):
            d = np.minimum(d, wall.max(1))
        else:
            d = np.maximum(d, -wall.max(1))
    # Snap crossings within a fraction of a pixel to a lattice vertex
    # so that near-coincident float32 vertices merge during extraction.
    d[abs(d) < 0.0005] = 0
    v, f, *_ = marching_cubes(d.reshape(2 * size + 1), 0, allow_degenerate=False)
    obj = trimesh.Trimesh(v - size + offset + p[:3], f, process=False)
    if obj.volume < 0:
        obj.invert()
    return obj


def foot(vs, p, base, cut=None):
    """Fit a shallow plinth only when both exposed top edges agree."""
    from ..inputs.images import View

    if len(vs) != 5:
        return
    n = len(vs[0].mask)
    profiles = []
    for view in vs[:2]:
        mask = view.mask.copy()
        mask[:base] = False
        y, x = np.nonzero(mask)
        if not len(y) or not 6 <= np.ptp(y) <= 0.15 * n or np.ptp(x) < 3 * np.ptp(y):
            return
        if (nd.binary_fill_holes(mask) != mask).any():
            return
        profiles.append(View(view.name, view.rgb, mask))
    q, e = fit(*profiles, n, np.tan(p[7]))
    if e > 0.16 or q[6] < 1 or abs(q[8]) > 0.04:
        return
    top = vs[-1].mask

    def project(r, view):
        obj = solid(r)
        return np.isfinite(Mesh(obj.vertices * 2 / n, obj.faces).render(view, n)[0])

    upper = project(p, "top")
    exposed = top & ~nd.binary_dilation(upper, iterations=2)
    if exposed.sum() < 0.035 * n * n:
        return
    q = snap(q, profiles + [vs[-1]], n, True, hidden=upper)
    mask = project(q, "top")
    diff = top ^ (mask | upper)
    if cut is not None and diff.sum() > 0.003 * n * n:
        # At grazing angles the plinth may hide most of the top outline.
        # Alternate the two fits once, using only each part's exposed edges.
        refined = snap(p, vs, cut, True, hidden=mask)
        upper = project(refined, "top")
        q = snap(q, profiles + [vs[-1]], n, True, hidden=upper)
        mask = project(q, "top")
        diff = top ^ (mask | upper)
    if (
        diff.sum() > 0.003 * n * n
        or (diff & ~nd.binary_dilation(upper) & nd.binary_erosion(top)).any()
    ):
        return
    if any((project(q, v.name) ^ v.mask).sum() > 0.12 * n for v in profiles):
        return
    return q


def platform_row(masks, cut):
    # End the cut at the next broad assembly. Rebuild only straight,
    # uninterrupted supports to avoid leaving a horizontal remnant.
    limits = []
    for q in masks:
        below = np.flatnonzero(q[cut + 3 :].sum(1) > 1.7 * q[cut + 3].sum())
        if not len(below):
            raise ValueError("Missing lower platform")
        limits.append(cut + 3 + below[0])
    base = min(limits)
    if base - cut < 7 or any(
        (q[cut + 2 : base - 1] != q[cut + 3]).any() for q in masks
    ):
        raise ValueError("Nonuniform neck")
    return base


def replace(m, n, p, cut, shift, vs, tool=None, dense=False):
    from .sections import spans

    masks = [v.mask for v in vs[:2]]
    runs = [spans(q[cut + 3]) for q in masks]
    if len(runs[0]) != len(runs[1]) or len(runs[0]) not in (1, 2):
        raise ValueError("ambiguous neck")
    if p[7] < 0:
        runs[1] = runs[1][::-1]
    base = platform_row(masks, cut)
    plinth = foot(vs, p, base, cut)
    if plinth is None:
        obj = trimesh.Trimesh(m.vertices * n / 2, m.faces, process=False)
        trim = trimesh.creation.box([n * 2, n, n * 2]).apply_translation(
            [0, n - base + shift, 0]
        )
        lower = trimesh.boolean.difference([obj, trim], engine="manifold")
    else:
        lower = extract(plinth, shift)
    offset = 0 if shift == 0.19 else shift
    if dense:
        offset = np.array([*((0.5 - p[:2]) % 1), offset], dtype="f")
    upper = extract(p, offset, tool)
    pieces = [lower, upper]
    for u, v in zip(*runs):
        w, d = np.ptp(u), np.ptp(v)
        if min(w, d) < 3 or max(w, d) > 0.16 * n or max(w, d) > 1.5 * min(w, d):
            raise ValueError("Uncertain neck")
        x, z = u.mean() - n / 2, v.mean() - n / 2
        along = abs((z - p[2]) * np.cos(p[7]) - (x - p[0]) * np.sin(p[7]))
        if along > p[5] + p[6]:
            raise ValueError("Off-axis neck")
        y = n / 2 - base - max(w, d) if plinth is None else plinth[1]
        post = trimesh.creation.cylinder(
            1,
            segment=[[0, y, 0], [0, p[1] if tool is None else p[1] - p[4], 0]],
            sections=32,
        )
        post.vertices = post.vertices * [w / 2, 1, d / 2] + [x, 0, z]
        pieces.append(post)
    if dense:
        # Preserve the sampling lattice for vertex paint through coplanar
        # Boolean simplification by assigning distinct source face IDs.
        import manifold3d as md

        def part(obj):
            return md.Manifold(
                md.Mesh(
                    np.asarray(obj.vertices, dtype="f"),
                    np.asarray(obj.faces, dtype="uint32"),
                    face_id=np.arange(len(obj.faces), dtype="uint32"),
                )
            )

        merged = md.Manifold.batch_boolean(
            [part(q) for q in pieces], md.OpType.Add
        ).to_mesh()
        out = trimesh.Trimesh(
            merged.vert_properties[:, :3], merged.tri_verts, process=False
        )
    else:
        out = trimesh.boolean.union(pieces, engine="manifold")
    return Mesh((out.vertices * 2 / n).astype("f").astype(float), out.faces), len(
        runs[0]
    )


def axis(top):
    z, x = np.nonzero(top)
    lo, hi = x.min(), x.max()
    width = hi - lo
    if width < 30:
        raise ValueError("Short rim")
    # End strips often see the panel without occlusion by a base.
    u = np.arange(lo, hi + 1)
    a = top.argmax(0)[u]
    b = len(top) - 1 - top[::-1].argmax(0)[u]
    ok = b >= a
    if not ok.all():
        raise ValueError("Broken rim")
    # A long straight section must occur on each side of the outline.
    span = max(8, int(width * 0.18))
    best = []
    for line in [a, b]:
        win = np.lib.stride_tricks.sliding_window_view(line.astype(float), span)
        j = np.arange(span) - (span - 1) / 2
        slopes = win @ j / (j @ j)
        err = np.mean(abs(win - win.mean(1)[:, None] - slopes[:, None] * j), axis=1)
        best.append(slopes[err < 0.36])
    if any(not len(q) for q in best):
        raise ValueError("No linear rim")
    m = np.median(np.concatenate(best))
    if abs(m) > 0.85 or any((abs(q - m) < 0.04).sum() < 4 for q in best):
        raise ValueError("No parallel rims")
    return m


def flat(p, views, *, allow_ink=True):
    B = matrix(*p[7:])
    n = len(views[0].mask)
    y, x = np.indices((n, n))
    uv = np.stack([x - (n - 1) / 2, (n - 1) / 2 - y], -1)
    # Test visible flat interiors independently. This avoids filling a
    # recess solely because its outer silhouette resembles a rounded box.
    for q in views:
        a = q.R @ B
        for axis in range(3):
            if abs(a[2, axis]) < 0.22:
                continue
            other = [j for j in range(3) if j != axis]
            xy = (
                uv
                - (q.R @ p[:3])[:2]
                - a[:2, axis] * np.sign(a[2, axis]) * (p[3 + axis] + p[6])
            ) @ np.linalg.inv(a[:2, other]).T
            mask = (abs(xy) < p[3:6][other] - 2).all(2)
            if mask.sum() < 100:
                if axis == 2 and q.name in ("front", "back"):
                    return False
                continue
            if not q.mask[mask].all():
                return False
            vals = q.rgb[mask].astype(float)
            if (
                np.std(vals, axis=0).max() > 6
                or (abs(vals - np.median(vals, axis=0)).max(1) > 14).mean() > 0.01
            ) and not (allow_ink and axis == 2 and print_patch(vals)):
                return False
    return True


def relief(p, vs):
    candidate = recess(p, vs)
    if candidate is not None:
        return candidate
    return raised(p, vs)


def proposals(views, *, holes=False, shell=False):
    from ..inputs.images import View
    from .rim_depth import CYCLE, inclined
    from .sections import spans

    by_name = {v.name: v for v in views}
    top = by_name["top"]
    n = len(top.mask)
    for k, name in enumerate(CYCLE):
        group = [by_name[CYCLE[(j + k) % 4]] for j in range(4)]
        raw = group
        if holes:
            if not (nd.binary_fill_holes(group[0].mask) & ~group[0].mask).any():
                continue
            group = [
                View(v.name, v.rgb, nd.binary_fill_holes(v.mask)) if i % 2 == 0 else v
                for i, v in enumerate(group)
            ]
        a, b = [v.mask for v in group[:2]]
        rows = np.flatnonzero(a.any(1))
        if len(rows) < 20:
            continue
        start, end = rows[0], rows[-1] + 1
        w = a.sum(1)
        peak = start + w[start : start + n // 7].argmax()
        width = w[peak]
        if width < 0.34 * n:
            continue
        decline = np.flatnonzero(w[peak:] < 0.37 * width)
        if not len(decline):
            continue
        cut = peak + decline[0]
        whole = cut >= end - 2
        if shell and whole:
            continue
        if whole:
            cut = end
        if not whole and (cut + 6 >= end or len(spans(a[cut + 2])) not in (1, 2)):
            continue
        if not 0.15 * width < cut - start < 1.1 * width:
            continue
        if any(
            not np.array_equal(group[i].mask[:cut], group[i + 2].mask[:cut, ::-1])
            for i in range(2)
        ):
            continue
        if not b[start:cut].any(1).all() or not a[start:cut].any(1).all():
            continue
        z = np.nonzero(b[:cut])[1]
        if np.ptp(z) > 0.95 * width or np.ptp(z) < 0.13 * width:
            continue
        if any(len(spans(row)) != 1 for row in a[start + 3 : cut - 3]):
            continue
        vs = [View(key, v.rgb, v.mask) for key, v in zip(CYCLE, group)]
        vs.append(View("top", np.rot90(top.rgb, k), np.rot90(top.mask, k)))
        line = None
        if (
            not whole
            and len(spans(a[cut + 2])) == 2
            and z.mean() < n / 2
            and cut + 2 < n
            and width >= 32
        ):
            line = inclined(vs, cut, width)
        try:
            slope = line[1] - line[0] if line is not None else axis(vs[-1].mask)
        except ValueError:
            continue
        if not 0.09 < abs(slope) < 0.83:
            continue
        p, e = fit(*vs[:2], cut, slope, vs[-1] if whole else None)
        if (
            p[6] < 1.25
            or e > 0.2
            or p[5] + p[6] < 4
            or p[5] + p[6] > 0.48 * (p[3] + p[6])
            or (
                not holes
                and not shell
                and not flat(p, vs, allow_ink=not whole)
                and (whole or relief(p, vs) is None)
            )
        ):
            continue
        params = snap(p, vs, cut, whole)
        if holes:
            vs = [View(key, v.rgb, v.mask) for key, v in zip(CYCLE, raw)] + vs[-1:]
            if whole or opening(params, vs, cut) is None:
                continue
        elif shell:
            # Keep the fitted body when the front depth is ambiguous. Only
            # consider assemblies with a separate, independently fitted foot.
            if e > 0.14 or not flat(params, [vs[2]], allow_ink=False):
                continue
            try:
                base = platform_row([v.mask for v in vs[:2]], cut)
                if foot(vs, params, base, cut) is None:
                    continue
            except (ValueError, RuntimeError):
                continue
        elif not flat(p, vs) and relief(params, vs) is None:
            continue
        yield name, vs, params, float(e), cut, whole


def excess(a, b, cut, n):
    # Use only the upper assembly. Compare paired front/back ray lengths.
    def thickness(m):
        return m.render("front", n)[0] + m.render("back", n)[0][:, ::-1]

    x, y = thickness(a), thickness(b)
    valid = np.isfinite(x) & np.isfinite(y)
    valid[cut:] = False
    valid = nd.binary_erosion(valid, iterations=max(3, n // 26))
    if valid.sum() < 0.025 * n * n:
        return 0.0
    return float(np.median(x[valid]) / max(1, np.median(y[valid])))


def boundary_only(m, result, views, before, after):
    from .contour import errors

    n = len(views[0].mask)
    if sum(after) - sum(before) > 0.05 * n:
        return False
    for view, prev, trial in zip(views, errors(m, views), errors(result, views)):
        if trial.sum() - float(prev.sum()) > min(0.05 * n, 0.002 * view.mask.sum()):
            return False
        edge = nd.binary_dilation(view.mask) ^ nd.binary_erosion(view.mask)
        if (trial & ~prev & ~edge).any():
            return False
    return True


def refine(m, views, *, _retry_top=False):
    from ..fusion.multiview import topology
    from ..inputs.images import ROT
    from ..mesh.surface import conflicts
    from .contour import errors, project

    n = len(views[0].mask)
    if n < 96 or n > 384:
        return m, None
    from itertools import chain

    for name, vs, p, error, cut, whole in chain(
        proposals(views), proposals(views, holes=True), proposals(views, shell=True)
    ):
        tool = opening(p, vs, cut)
        through = tool is not None
        dense = not whole and not through and not flat(p, vs, allow_ink=False)
        if dense and not flat(p, vs):
            tool = relief(p, vs)
        unresolved = dense and tool is None and not flat(p, vs)
        before = [int(q.sum()) for q in errors(m, views)]
        if _retry_top or (sum(before) < 0.2 * n and tool is not None and not through):
            # Near-exact silhouettes can conceal a missing pocket. Use
            # the independently fitted base to isolate exposed top edges
            # before enforcing the same final reprojection checks.
            try:
                base = platform_row([v.mask for v in vs[:2]], cut)
                lower = foot(vs, p, base, cut)
                if lower is None:
                    return m, None
                obj = solid(lower)
                hidden = np.isfinite(
                    Mesh(obj.vertices * 2 / n, obj.faces).render("top", n)[0]
                )
                p = snap(p, vs, cut, True, hidden)
                tool = relief(p, vs)
                if tool is None and not unresolved:
                    return m, None
            except (ValueError, RuntimeError):
                return m, None
        elif sum(before) < 0.1 * n:
            return m, None
        original = topology(m.vertices, m.faces)
        if original[0] != 1 or (whole and original[1]):
            return m, None
        aligned = Mesh(m.vertices @ ROT[name].T, m.faces)
        for shift in [0.0, 0.23, -0.31] if whole else [0.19, -0.27, 0.42]:
            try:
                if whole:
                    obj = extract(p, shift)
                    trial = Mesh(
                        (obj.vertices * 2 / n).astype("f").astype(float), obj.faces
                    )
                else:
                    trial, count = replace(
                        aligned,
                        n,
                        p,
                        cut,
                        shift,
                        vs,
                        tool,
                        dense=dense and tool is None,
                    )
                expected = topology(trial.vertices, trial.faces)
                if tool is not None and expected != (1, count - 1 + int(through)):
                    continue
                if whole and expected != original:
                    continue
                if not whole and (
                    expected[0] != 1 or not count - 1 <= expected[1] <= original[1]
                ):
                    continue
                if len(conflicts(trial.vertices, trial.faces)[0]):
                    continue
            except (ValueError, RuntimeError):
                continue
            out = project(trial, vs, steps=7, passes=3)
            result = Mesh(out.vertices @ ROT[name], out.faces)
            after = [int(q.sum()) for q in errors(result, views)]
            ratio = excess(aligned, out, cut, n)
            if unresolved and ratio < 1.5:
                continue
            if any(a > b for a, b in zip(after, before)) or sum(after) >= sum(before):
                # A clear overestimate of thickness can hide behind nearly
                # exact contours. Bound any tradeoff to the one-pixel rim.
                if (
                    whole
                    or ratio < 1.5
                    or error > 0.14
                    or not boundary_only(m, result, views, before, after)
                ):
                    # A plinth can hide the upper outline in the top view.
                    # Retry only a rejected assembly. Keep every acceptance
                    # check, including the per-view contour limits.
                    if (
                        not _retry_top
                        and not whole
                        and not through
                        and (unresolved or tool is not None)
                        and (unresolved or sum(before) >= 0.2 * n)
                        and ratio >= 1.5
                        and after[-1] > before[-1]
                        and all(a <= b for a, b in zip(after[:-1], before[:-1]))
                    ):
                        return refine(m, views, _retry_top=True)
                    return m, None
            if topology(result.vertices, result.faces) != expected or len(
                conflicts(result.vertices, result.faces)[0]
            ):
                return m, None
            return result, dict(
                axis=name,
                ink=bool(dense and tool is None and not unresolved),
                unresolved_face=unresolved,
                opening=(2 * tool[1][:2]).tolist() if through else None,
                recess_depth=float(2 * tool[1][2] - 2)
                if tool is not None and not through and not isinstance(tool, Raised)
                else None,
                raised_height=float(2 * tool.half[2] - 2)
                if isinstance(tool, Raised)
                else None,
                thickness_ratio=ratio,
                supports=0 if whole else int(count),
                whole=bool(whole),
                bounds=(2 * (p[3:6] + p[6])).tolist(),
                radius=float(p[6]),
                angles=np.rad2deg(p[7:]).tolist(),
                fit_error=error,
                before=before,
                mask_errors=after,
            )
        break
    return m, None

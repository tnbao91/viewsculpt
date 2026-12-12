"""Recover slender projections lost during volumetric fusion, in image pixels."""

from itertools import permutations

import numpy as np
import trimesh
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from ..fusion.multiview import topology
from ..mesh import Mesh
from ..mesh.surface import conflicts


def frames(m, views):
    n = len(views[0].mask)
    masks = {q.name: q.mask for q in views}
    planes = {}
    for name, (i, j), a in (
        ("front", (0, 2), masks["front"] & masks["back"][:, ::-1]),
        ("left", (0, 1), masks["left"] & masks["right"][:, ::-1]),
        ("top", (1, 2), masks["top"]),
    ):
        gap = a * nd.distance_transform_edt(~np.isfinite(m.render(name, n)[0]))
        planes[i, j] = (a, gap)
        planes[j, i] = (a.T, gap.T)
    return planes


def runs(row):
    return np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)


def traces(a, gap):
    starts, _ = nd.label(gap > 2, np.ones((3, 3)))
    for label, sl in enumerate(nd.find_objects(starts), 1):
        if sl[0].stop - sl[0].start < 9 or gap[sl].max() < 6:
            continue
        row = sl[0].start
        x = np.where(starts[row] == label)[0].mean()
        chain = []
        for r in range(row, len(a)):
            spans = runs(a[r])
            if not len(spans):
                break
            lo, hi = spans[np.argmin(abs((spans.sum(1) - 1) * 0.5 - x))]
            center = (lo + hi - 1) * 0.5
            if hi - lo > 10 or abs(center - x) > 2.5:
                break
            if (
                len(chain) > 6
                and hi - lo > 1.7 * np.median(np.array(chain)[-6:, 2]) + 1
            ):
                break
            chain.append([r, center, hi - lo])
            x = center
        if len(chain) < 12:
            continue
        r, x, w = np.array(chain).T
        if len(r) < 4 * np.median(w):
            continue
        slope, offset = np.polyfit(r, x, 1)
        if np.max(abs(x - r * slope - offset)) > 1:
            continue
        yield r, x, w


def proposals(planes):
    for axes in permutations(range(3)):
        i, j, k = axes
        a, g = planes[i, k]
        b, h = planes[i, j]
        c, _ = planes[j, k]
        if g.max() < 6:
            continue
        for sign in [1, -1]:
            for r, x, w in traces(a[::sign], g[::sign]):
                q = []
                for row, u in zip(r.astype(int), np.rint(x).astype(int)):
                    ids = np.flatnonzero(b[::sign][row] & c[:, u])
                    if not len(ids) and not q and row - r[0] < 2:
                        continue
                    if not len(ids) or np.ptp(ids) > 10:
                        break
                    q.append([row, ids.mean(), h[::sign][row, ids].max()])
                if len(q) < 7:
                    continue
                t, z, d = np.array(q).T
                slope, offset = np.polyfit(t, z, 1)
                if (
                    d.max() < 3
                    or abs(slope) > 2
                    or abs(t * slope + offset - z).max() > 1.1
                ):
                    continue
                path = np.stack(
                    [r if sign > 0 else len(a) - 1 - r, r * slope + offset, x], 1
                )
                if path.min() < 1 or path.max() > len(a) - 2:
                    continue
                yield axes, path, w


def tube(path, w, vert, faces, axes, n):
    # End the shaft at the merge of its visible contour. A short lateral
    # connection can then reach the surface without tilting the whole shaft.
    axis = path[-1] - path[0]
    length = np.linalg.norm(axis)
    axis /= length
    radius = nd.gaussian_filter1d(w * 0.5, 1.1) * np.sqrt(1 - axis[2] ** 2)
    base = path[-1] + axis * radius[-1] * 0.4
    tip = path[0] + axis * (radius[0] - 0.45)
    # Minimize the distance along the shaft more strongly than lateral distance.
    metric = np.eye(3) + np.outer(axis, axis)
    tri = ((vert[:, axes] - base) @ metric)[faces]
    limit = max(6, radius[-1] * 5)
    tri = tri[(tri.min(1) <= limit).all(1) & (tri.max(1) >= -limit).all(1)]
    if not len(tri):
        return
    nearest = trimesh.triangles.closest_point(tri, np.zeros((len(tri), 3)))
    cost = (nearest**2).sum(1)
    if cost.min() > limit**2:
        return
    anchor = base + nearest[np.argmin(cost)] @ np.linalg.inv(metric)
    lo = np.floor(np.minimum(np.minimum(tip, base), anchor) - radius.max() - 3).astype(
        int
    )
    hi = np.ceil(np.maximum(np.maximum(tip, base), anchor) + radius.max() + 3).astype(
        int
    )
    if np.prod(hi - lo) > 3000000:
        return
    p = np.moveaxis(np.indices(hi - lo), 0, -1) + lo

    def capsule(a, b, rad):
        vec = b - a
        s = np.clip(((p - a) @ vec) / max(vec @ vec, 1e-7), 0, 1)
        return np.interp(s, np.linspace(0, 1, len(rad)), rad) - np.linalg.norm(
            p - a - s[..., None] * vec, axis=-1
        )

    field = capsule(tip, base, radius)
    if np.linalg.norm(anchor - base) > radius[-1] * 0.5:
        field = np.maximum(field, capsule(base, anchor, [radius[-1] * 0.9] * 2))
    if field.max() <= 0:
        return
    v, f, *_ = marching_cubes(field, 0.0)
    v = (
        ((v + lo)[:, np.argsort(axes)] - (n - 1) * 0.5)[:, [2, 0, 1]]
        * [1, -1, 1]
        * 2
        / n
    )
    tipmesh = trimesh.Trimesh(v, f, process=False)
    if tipmesh.volume < 0:
        tipmesh.invert()
    return tipmesh


def repair(m, views):
    n = len(views[0].mask)
    planes = frames(m, views)
    changes = []

    def loss(obj):
        return np.array(
            [
                np.count_nonzero(np.isfinite(obj.render(q.name, n)[0]) ^ q.mask)
                for q in views
            ]
        )

    from itertools import islice

    for axes, path, w in islice(proposals(planes), 16):
        vert = m.vertices[:, [1, 2, 0]] * [-n / 2, n / 2, n / 2] + (n - 1) / 2
        tip = tube(path, w, vert, m.faces, axes, n)
        if tip is None or not tip.is_volume:
            continue
        import manifold3d  # noqa: F401

        before = loss(m)
        trial = trimesh.boolean.union(
            [trimesh.Trimesh(m.vertices, m.faces, process=False), tip],
            engine="manifold",
        )
        v = np.asarray(trial.vertices, dtype="f").astype(float)
        f = np.asarray(trial.faces)
        if not trial.is_volume:
            continue
        parts, loops = topology(m.vertices, m.faces)
        count, handles = topology(v, f)
        if loops != handles or count > parts:
            continue
        if count < parts:
            if count != 1 or not all(
                nd.label(q.mask, np.ones((3, 3)))[1] == 1 for q in views
            ):
                continue
            original = trimesh.Trimesh(m.vertices, m.faces, process=False)
            fragments = original.split(only_watertight=False)
            if max(p.volume for p in fragments) < 0.995 * original.volume:
                continue
        cand = Mesh(v, f)
        after = loss(cand)
        if np.any(after > before) or np.sum(before - after) < 24:
            continue
        if len(conflicts(v, f)[0]):
            continue
        changes.append(
            dict(
                axes=axes,
                base=path[-1].tolist(),
                tip=path[0].tolist(),
                saved=(before - after).tolist(),
            )
        )
        m = cand
    return m, changes


def finish(result, views, n):
    v, f, history, extra = result
    report = extra["multiview"]
    if (
        report.get("selected") not in ("joint", "standard")
        or sum(report.get("mask_errors", [])) < 24
    ):
        return result
    try:
        obj = Mesh((v * 2 / n).astype("f").astype(float), f)
        fixed, changes = repair(obj, views)
        if not changes:
            return result
        from ..geometry.contour import errors

        report["parts"], report["handles"] = topology(fixed.vertices, fixed.faces)
        report["extremities"] = changes
        report["mask_errors"] = [int(mask.sum()) for mask in errors(fixed, views)]
        return fixed.vertices * (n / 2), fixed.faces, history, extra
    except (ImportError, ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        report["extension_error"] = str(e)[:160]
        return result

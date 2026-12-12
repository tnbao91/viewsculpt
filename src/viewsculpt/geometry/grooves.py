"""Detect straight recessed slots with two opposed pairs of shaded edges."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.clay_math import pooled_light
from ..inputs.images import ROT
from ..mesh import Mesh
from ..mesh.surface import conflicts


def scans(gray, mask, base):
    # Canonical profile with dark leading walls on both axes.
    h, w = gray.shape
    dark = (gray < base - 22) & (gray <= nd.minimum_filter1d(gray, 5, axis=0) + 0.05)
    even = (
        nd.maximum_filter1d(gray, 3, axis=1) - nd.minimum_filter1d(gray, 3, axis=1) < 3
    )
    runs = nd.binary_opening(
        dark & even & nd.binary_erosion(mask, iterations=3),
        np.ones((1, max(14, w // 10))),
    )
    labels, _ = nd.label(runs)
    for y, x in nd.find_objects(labels):
        length = x.stop - x.start
        a = (y.start + y.stop - 1) // 2
        c = (x.start + x.stop) // 2
        stripe = slice(c - length // 4, c + length // 4 + 1)
        p = np.median(gray[:, stripe], axis=1)
        if a < 5 or abs(p[a - 4] - base) > 12:
            continue
        for gap in range(7, min(30, length // 2, h - a - 4)):
            b = a + gap
            if p[b] < base + 7 or p[b] < max(p[b - 1], p[b + 1]):
                continue
            if abs(p[b + 3] - base) > 12 and abs(p[b + 2] - base) > 10:
                continue
            j = (a + b) // 2
            if abs(p[j] - base) > 9:
                continue
            q = np.median(gray[j - 1 : j + 2], axis=0)
            if x.start < 7 or x.stop > w - 7:
                continue
            left = x.start - 6 + np.argmin(q[x.start - 6 : x.start + 2])
            right = x.stop - 2 + np.argmax(q[x.stop - 2 : x.stop + 6])
            if q[left] > base - 16 or q[right] < base + 6:
                continue
            if min(left, w - right) < 4 or right - left < 2.5 * gap:
                continue
            if not mask[a - 2 : b + 3, left - 2 : right + 3].all():
                continue
            if np.mean(abs(gray[j, left + 4 : right - 3] - base) < 10) < 0.8:
                continue
            if (
                np.mean(gray[a, left + 4 : right - 3] < base - 18) < 0.8
                or np.mean(gray[b, left + 4 : right - 3] > base + 5) < 0.6
            ):
                continue
            yield int(left), int(right), int(a), int(b)
            break


def detect(mesh, views):
    samples = []
    depths = []
    n = len(views[0].mask)
    for view in views:
        z, g = mesh.render(view.name, n)
        mask = nd.binary_erosion(view.mask) & np.isfinite(z)
        samples.append((g[mask], view.rgb.mean(2)[mask]))
        depths.append(z)
    lit, dark = pooled_light(samples)
    base = max(lit[2] + lit[3], dark[2] + dark[3])
    for view, z in zip(views, depths, strict=True):
        for swap in [False, True]:
            flipx, flipy = lit[0] > 0, lit[1] < 0

            def direct(a, swap=swap):
                b = a[:: -1 if flipy else 1, :: -1 if flipx else 1]
                return b.T if swap else b

            for left, right, a, b in scans(
                direct(view.rgb.mean(2)), direct(view.mask), base
            ):
                d = direct(z)
                mid = slice(left + 4, right - 3)
                j = (a + b) // 2
                rim = d[a - 5 : a - 2, mid]
                if not np.isfinite(rim).all():
                    continue
                plane = np.median(rim)
                floor = np.median(d[j - 1 : j + 2, mid])
                if not np.isfinite(floor) or not 1.5 < plane - floor < b - a:
                    continue
                if swap:
                    left, right, a, b = a, b, left, right
                if flipx:
                    left, right = n - 1 - right, n - 1 - left
                if flipy:
                    a, b = n - 1 - b, n - 1 - a
                patch_rgb = view.rgb[a : b + 1, left : right + 1].astype(float)
                if np.percentile(np.ptp(patch_rgb, axis=2), 95) > 22:
                    continue
                yield view.name, (left, right, a, b), plane, floor


def boundary(f):
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    _, idx, num = np.unique(
        np.sort(edges, axis=1), axis=0, return_counts=True, return_index=True
    )
    outer = edges[idx[num == 1]]
    links = dict(outer)
    if not links or len(links) != len(outer):
        raise ValueError("Branched boundary")
    chain = [next(iter(links))]
    while chain[-1] in links:
        chain.append(links.pop(chain[-1]))
    if links or chain[-1] != chain[0]:
        raise ValueError("Expected a single loop")
    return np.array(chain[:-1])


def patch(mesh, n, info):
    """Replace one disk with concentric rounded rectangles in camera space."""
    try:
        import manifold3d
    except ImportError as exc:
        raise ValueError("Install viewsculpt[surface] for slot triangulation") from exc
    margin, lip, offset = 2.4, 1.85, 0.12
    name, (left, right, a, b), plane, floor = info
    R = ROT[name]
    mid = (n - 1) / 2
    xyz = mesh.vertices @ R.T * (n / 2)
    center = np.array([(left + right) / 2 - mid, mid - (a + b) / 2])
    wh = np.array([(right - left) / 2, (b - a) / 2]) + offset
    radius = 2.4
    z = xyz[:, 2]
    h = abs(xyz[:, :2] - center) - wh + radius
    dist = np.linalg.norm(np.maximum(h, 0), axis=1) + np.minimum(h.max(1), 0) - radius
    cut = ((dist < margin) & (z > floor - 4) & (z < plane + 4))[mesh.faces].any(1)
    loop = boundary(mesh.faces[cut])
    if dist[loop].min() < lip or abs(z[loop] - plane).max() > 8:
        raise ValueError("Slot boundary crosses another surface")
    # Ease the surrounding surface onto the same plane as the lip.
    fall = np.clip((min(25, wh.max()) - dist) / (min(25, wh.max()) - margin), 0, 1)
    fall *= np.clip((z - floor + 4) / 3, 0, 1) * np.clip((plane + 5 - z) / 4, 0, 1)
    z += fall * (plane - z)
    # One opening width is a prior. Axial views may hide any wall extension.
    depth = wh.min() * 2
    buf = [xyz]
    faces = [mesh.faces[~cut]]
    theta = np.linspace(0, np.pi / 2, 5)

    def ring(s, t):
        points = []
        for j, (i, k) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            ang = theta + j * np.pi / 2
            arc = (wh - radius) * [i, k] + (radius + s) * np.stack(
                [np.cos(ang), np.sin(ang)], 1
            )
            points.extend(arc)
            delta = np.zeros(2)
            delta[j % 2] = -2 * (wh[j % 2] - radius) * [i, k][j % 2]
            for u in np.linspace(0, 1, int(np.ceil(abs(delta).sum())) + 1)[1:-1]:
                points.append(arc[-1] + u * delta)
        p = np.array(points) + center
        start = sum(map(len, buf))
        buf.append(np.column_stack([p, np.full(len(p), plane - t)]))
        return np.arange(start, start + len(p))

    prev = None
    for s, t in (
        [(lip, 0)]
        + [(lip * (1 - np.sin(q)), lip * (1 - np.cos(q))) for q in theta[1:]]
        + [(0, lip + 1), (0, depth - lip - 1)]
        + [(-lip * (1 - np.cos(q)), depth - lip * (1 - np.sin(q))) for q in theta]
    ):
        ids = ring(s, t)
        if prev is None:
            f = manifold3d.triangulate([xyz[loop, :2], buf[-1][::-1, :2]])
            faces.append(np.r_[loop, ids[::-1]][f])
        else:
            faces.extend(
                [
                    np.stack(tri, 1)
                    for tri in [
                        (prev, np.roll(prev, -1), ids),
                        (ids, np.roll(prev, -1), np.roll(ids, -1)),
                    ]
                ]
            )
        prev = ids
    faces.append(ids[manifold3d.triangulate([buf[-1][:, :2]], allow_convex=False)])
    v = np.vstack(buf) @ R * (2 / n)
    used, idx = np.unique(np.vstack(faces).ravel(), return_inverse=True)
    out = Mesh(v[used], idx.reshape(-1, 3))
    if len(out.vertices) * 2 - len(out.faces) != len(mesh.vertices) * 2 - len(
        mesh.faces
    ):
        raise ValueError("Euler characteristic changed")
    if len(conflicts(out.vertices.astype("f").astype(float), out.faces)[0]):
        raise ValueError("Degenerate or intersecting triangles")
    return out


def restore(mesh, views):
    """Keep the refitted candidate only when it improves the five-view fit."""
    import trimesh

    from ..fusion.clay import measure, relight
    from ..refinement.detail import refine_detail
    from ..refinement.envelope import compare

    n = len(views[0].mask)
    report = dict(
        selected=False,
        trials=[],
        depth_prior="one opening width; hidden depth ambiguous",
    )
    obj = mesh
    for info in detect(mesh, views):
        name, box, plane, floor = info
        x0, x1, y0, y1 = box
        trial = dict(
            view=name,
            bounds=box,
            initial_depth=float(plane - floor),
            proposed_depth=min(x1 - x0, y1 - y0) + 0.24,
            patched=False,
        )
        report["trials"].append(trial)
        try:
            obj = patch(obj, n, info)
            trial["patched"] = True
        except ValueError as exc:
            trial["reason"] = str(exc)[:180]
    if obj is mesh:
        return mesh, report
    before = measure(mesh, views)
    obj, first = refine_detail(obj, views, measure(obj, views))
    obj, second = relight(obj, views, measure(obj, views))
    obj, last = refine_detail(obj, views, measure(obj, views))
    after = measure(obj, views)
    drift, holes = compare(mesh, obj, views)
    old = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    final = trimesh.Trimesh(
        obj.vertices.astype("f").astype(float), obj.faces, process=False
    )
    ratio = float(final.volume / old.volume)
    if not np.isfinite([ratio, after, before]).all():
        raise ValueError("Nonfinite groove fit")
    ok = bool(
        after < before * 0.99
        and 0.94 <= ratio <= 1.06
        and max(drift) < 0.002
        and max(holes, default=0) <= 0.02
        and final.is_volume
        and final.body_count == 1
        and final.euler_number == old.euler_number
        and not len(conflicts(final.vertices, obj.faces)[0])
    )
    report.update(
        selected=ok,
        before=before,
        after=after,
        volume_ratio=ratio,
        mask_drift=drift,
        hole_drift=holes,
        passes=[first["selected"], second["accepted"], last["selected"]],
    )
    return (obj if ok else mesh), report

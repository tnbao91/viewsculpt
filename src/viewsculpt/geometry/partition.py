"""Reconstruct long, parallel raised dividers in a supported rectangular recess."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.clay import measure
from ..mesh import Mesh
from ..mesh.surface import conflicts
from .contour import errors
from .keybed import stripes


def restore(g):
    # A regularized inverse of mild Gaussian resampling. Use for locating
    # edges only. All validation uses the original images.
    padded = np.pad(g, 16, mode="edge")
    k = np.zeros_like(padded, dtype=float)
    k[0, 0] = 1
    f = np.fft.rfft2(nd.gaussian_filter(k, 0.65, mode="wrap"))
    return np.fft.irfft2(np.fft.rfft2(padded) * f.conj() / (abs(f) ** 2 + 0.001))[
        16:-16, 16:-16
    ]


def openings(g, mask):
    base = np.median(g[mask])
    active = (g < base - 48) & nd.binary_erosion(mask, iterations=8)
    horizontal = list(stripes(active.T, g.T))
    for a, y0, end in stripes(active, g):
        for c, x0, right in horizontal:
            if (
                max(abs(a - x0), abs(c - y0)) > 9
                or min(a, c, 192 - end, 192 - right) < 10
                or min(right - a, end - c) < 45
            ):
                continue
            box = []
            for arr, x, r, i, j in [(g, a, right, c, end), (g.T, c, end, a, right)]:
                row = np.median(arr[i + 6 : j - 6], 0)
                k = max(
                    range(r - 7, r + 8),
                    key=lambda k: (
                        (row[k - 1] + row[k + 1] - 2 * row[k])
                        if abs(row[k] - base) < 24
                        and min(row[k - 1], row[k + 1]) >= base - 2
                        else -100
                    ),
                )
                if (
                    abs(row[k] - base) >= 24
                    or min(row[k - 1], row[k + 1]) < base - 2
                    or row[k - 1] + row[k + 1] - 2 * row[k] < 3
                ):
                    break
                box.extend([x, k + 1])
            if len(box) == 4 and min(box[1] - a, box[3] - c) >= 42:
                yield box


def ribs(g, box):
    a, b, c, d = box
    base = np.median(g[c:d, a:b])
    for axis, (arr, x, r, i, j) in enumerate([(g, a, b, c, d), (g.T, c, d, a, b)]):
        row = np.median(arr[i + 10 : j - 10], 0)
        for k in range(x + 14, r - 10):
            if (
                not row[k] < base - 45
                or row[k - 1] - row[k] < 20
                or row[k - 3] - row[k] < 47
            ):
                continue
            if row[k + 1] < row[k] - 12:
                continue
            start = k - 4
            while start > x + 4 and row[start] < base + 9:
                start -= 1
            left = start - 1
            if not 6 <= k + 1 - left <= 20:
                continue
            mid = (left + k + 1) // 2
            end = np.median(arr[:, mid - 1 : mid + 1], 1)
            last = j - 21 + np.argmin(end[j - 21 : j - 3])
            first = i + 3 + np.argmax(end[i + 3 : i + 21])
            if end[last] > base - 27 or end[first] < base + 3:
                continue
            if (
                last + 1 - first < max(2.4 * (k + 1 - left), 0.5 * (j - i))
                or min(first - i, j - last - 1) < 4
            ):
                continue
            if (arr[first + 3 : last - 2, k] < base - 32).mean() < 0.78:
                continue
            rect = (
                [first, last + 1, left, k + 1]
                if axis
                else [left, k + 1, first, last + 1]
            )
            yield list(map(int, rect))


def detect(m, vs):
    if (
        len(vs) != 5
        or {v.name for v in vs} != {"front", "left", "right", "back", "top"}
        or any(v.mask.shape != (192, 192) for v in vs)
    ):
        raise ValueError("Expected five registered clay views at 192 px")
    top = next(v for v in vs if v.name == "top")
    yy, xx = np.where(top.mask)
    results = []
    for v in vs:
        if v.name == "top" or v.mask.sum() < 1200:
            continue
        g = v.rgb.mean(2)
        for sharp in [False, True]:
            field = restore(g) if sharp else g
            candidates = []
            for box in openings(field, v.mask):
                a, b, c, d = box
                if (
                    min(a, c, 192 - b, 192 - d) < 7
                    or not v.mask[c - 6 : d + 6, a - 6 : b + 6].all()
                ):
                    continue
                parts = list(ribs(field, box))
                if not 1 <= len(parts) <= 4:
                    continue
                if len({r - left > h - f for left, r, f, h in parts}) != 1:
                    continue
                # Orthogonal silhouette supplies the rim height, not the hidden wall length.
                u, _, z = (np.c_[xx - 95.5, np.zeros(len(yy)), yy - 95.5] @ v.R.T).T
                support = np.full(192, -np.inf)
                np.maximum.at(support, (u + 95.5).astype(int), z + 0.5)
                lip = float(np.median(support[a:b]))
                if not np.isfinite(lip) or np.mean(abs(support[a:b] - lip) < 1) < 0.9:
                    continue
                z = m.render(v.name, 192)[0]
                if not np.isfinite(z[c - 5 : d + 5, a - 5 : b + 5]).all():
                    continue
                floor = np.zeros_like(v.mask)
                floor[c + 5 : d - 5, a + 5 : b - 5] = True
                caps = []
                for left, r, f, h in parts:
                    if (
                        min(left - a, b - r, f - c, d - h) < 4
                        or not floor[f + 2 : h - 2, left + 2 : r - 2].all()
                    ):
                        break
                    floor[f - 3 : h + 3, left - 3 : r + 3] = False
                    caps.append(np.median(z[f + 2 : h - 2, left + 2 : r - 2]))
                if len(caps) != len(parts) or floor.sum() < 1000:
                    continue
                prior = float(np.median(z[floor]))
                if (
                    min(caps) < prior + 2
                    or max(caps) > lip + 1.5
                    or not 5.5 < lip - prior < 14
                ):
                    continue
                # Do not erase unrelated details or already planar floors.
                if (
                    np.std(z[floor]) < 0.6
                    or (np.hypot(*np.gradient(g))[floor] > 20).mean() > 0.025
                ):
                    continue
                # Axial views hide the straight segment. Add a bounded wall
                # allowance once, using the unmodified reconstruction.
                depth = float(np.clip(lip - prior + 5, 9, 15))
                far = next(o for o in vs if o.R[2] @ v.R[2] < -0.99)
                back = -m.render(far.name, 192)[0][:, ::-1][
                    c - 2 : d + 2, a - 2 : b + 2
                ]
                if not np.all(lip - depth - back > 7):
                    continue
                candidates.append(
                    dict(
                        view=v.name,
                        box=box,
                        parts=parts,
                        lip=lip,
                        prior_floor=prior,
                        restored=sharp,
                        assumed_depth=depth,
                        assumed_height=0.56 * depth,
                        depth_ambiguous=True,
                    )
                )
            if candidates:
                results.extend(candidates)
                break
    if len(results) != 1:
        raise ValueError("No unique supported partition")
    return results[0]


def rounded(rect, z0, z1, radius, up=False):
    a, b, c, d = rect
    import manifold3d as md

    w, h = (b - a) / 2, (d - c) / 2
    R = min(radius + 1.6, w - 0.3, h - 0.3)
    radius = min(radius, R - 0.1)
    rings = []
    for t in np.linspace(0, np.pi / 2, 6):
        dz = radius * (1 - np.cos(t))
        dr = radius * (1 - np.sin(t))
        rings.append((z1 - dz if up else z0 + dz, dr))
    rings.append((z0 if up else z1, 0))
    if up:
        rings = rings[::-1]
    verts = []
    faces = []
    for z, dr in rings:
        for j, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
            for t in np.linspace(j * np.pi / 2, (j + 1) * np.pi / 2, 7):
                verts.append(
                    [
                        (a + b) / 2 - 96 + sx * (w - R) + (R - dr) * np.cos(t),
                        96 - (c + d) / 2 + sy * (h - R) + (R - dr) * np.sin(t),
                        z,
                    ]
                )
    n = 28
    for j in range(len(rings) - 1):
        for i in range(n):
            x = j * n + i
            y = j * n + (i + 1) % n
            faces.extend([[x, y, y + n], [x, y + n, x + n]])
    for j in [0, len(rings) - 1]:
        m = len(verts)
        verts.append([(a + b) / 2 - 96, 96 - (c + d) / 2, rings[j][0]])
        for i in range(n):
            x = j * n + i
            y = j * n + (i + 1) % n
            faces.append([m, x, y] if j else [m, y, x])
    return md.Manifold(md.Mesh(np.array(verts, "f"), np.array(faces, "I")))


def carve(m, v, box, parts, lip, depth, height, *, fill_bottom=None):
    try:
        import manifold3d as md
    except ImportError as exc:
        raise ValueError("Partition reconstruction requires manifold3d") from exc
    src = md.Manifold(
        md.Mesh(np.array(m.vertices @ v.R.T * 96, "f"), np.array(m.faces, "I"))
    )
    floor = lip - depth
    a, b, c, d = box
    if fill_bottom is None:
        fill_bottom = floor - 4
    elif not np.isfinite(fill_bottom) or fill_bottom > floor - 4:
        raise ValueError("Insufficient fill depth")
    fill = rounded(
        [a - 1.25, b + 1.25, c - 1.25, d + 1.25], fill_bottom, floor + 1.85, 2
    )
    obj = (src + fill) - rounded(box, floor, lip + 12, 4)
    for rect in parts:
        obj += rounded(rect, floor - 3, floor + height, 2, True)
    obj = obj.simplify(0.00015)
    if (
        obj.status() != md.Error.NoError
        or obj.is_empty()
        or obj.genus() != src.genus()
        or len(obj.decompose()) != 1
    ):
        raise ValueError("Unsafe partition topology")
    data = obj.to_mesh()
    return Mesh(
        (np.array(data.vert_properties[:, :3], float) @ v.R / 96)
        .astype("f")
        .astype(float),
        np.array(data.tri_verts, np.int64),
    )


def refine(m, vs):
    if m.colors is not None:
        raise ValueError("Expected unpainted clay")
    base = Mesh(m.vertices.astype("f").astype(float), m.faces.astype(np.int64))
    p = detect(base, vs)
    v = next(q for q in vs if q.name == p["view"])
    obj = carve(
        base, v, p["box"], p["parts"], p["lip"], p["assumed_depth"], p["assumed_height"]
    )
    if conflicts(obj.vertices, obj.faces)[0].size:
        raise ValueError("Unstable partition surface")
    if any((y & ~x).any() for x, y in zip(errors(base, vs), errors(obj, vs))):
        raise ValueError("New mask errors")
    a, b, c, d = p["box"]
    z = obj.render(v.name, 192)[0]
    target = p["lip"] - p["assumed_depth"]
    region = np.zeros_like(v.mask)
    region[c + 5 : d - 5, a + 5 : b - 5] = True
    for left, r, f, h in p["parts"]:
        if not np.all(
            abs(z[f + 2 : h - 2, left + 2 : r - 2] - target - p["assumed_height"]) < 0.5
        ):
            raise ValueError("Incomplete divider")
        region[f:h, left:r] = False
    if not np.all(abs(z[region] - target) < 0.4):
        raise ValueError("Incomplete floor")
    old, new = measure(base, vs), measure(obj, vs)
    # Changing the tessellation also changes the normal interpolation. Bound
    # the increase in shading loss by the area being replaced.
    if not new - old < 18 * (b - a) * (d - c):
        raise ValueError("Excessive shading change")
    return obj, dict(p, selected=True, photo_before=old, photo_after=new)

"""Level the floor of an inset with broad shading outside its fillets."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.clay import measure
from ..mesh import Mesh
from ..mesh.surface import guard
from .contour import errors
from .grip import preserve
from .keybed import polish, stripes


def edges(g, mask):
    if mask.shape != (192, 192) or mask.sum() < 1200:
        return
    base = np.median(g[mask])
    active = (g < base - 48) & nd.binary_erosion(mask, iterations=8)
    horizontal = list(stripes(active.T, g.T))
    for a, y0, end in stripes(active, g):
        for c, x0, right in horizontal:
            if (
                max(abs(a - x0), abs(c - y0)) > 9
                or min(a, c, 192 - end, 192 - right) < 10
                or min(right - a, end - c) < 38
            ):
                continue
            bounds = []
            widths = []
            for arr, x, r, i, j in [(g, a, right, c, end), (g.T, c, end, a, right)]:
                row = np.median(arr[i + 7 : j - 7], 0)
                # A broad dark shoulder precedes a narrow low point. On the
                # opposite side, locate the trough between two highlights.
                if (
                    row[x - 3] > base - 15
                    or row[x] > base - 45
                    or row[x - 1] < row[x] + 4
                ):
                    break
                k = max(
                    range(r - 6, r + 6),
                    key=lambda k: min(row[k - 1], row[k + 1]) - row[k],
                )
                if min(row[k - 1], row[k + 1]) - row[k] < 5 or abs(row[k] - base) > 22:
                    break
                width = int(np.argmax(row[x : x + 10] > base - 5))
                if not 3 <= width <= 7:
                    break
                widths.append(width)
                bounds.extend([x, k + 1])
            if len(widths) == 2 and abs(widths[0] - widths[1]) <= 1:
                yield bounds, float(np.mean(widths))


def detect(m, vs):
    if (
        len(vs) != 5
        or {v.name for v in vs} != {"front", "back", "left", "right", "top"}
        or any(v.mask.shape != (192, 192) for v in vs)
    ):
        raise ValueError("Expected five registered views at 192 px")
    top = next(v for v in vs if v.name == "top")
    candidates = []
    for v in vs:
        if v.name == "top":
            continue
        g = v.rgb.mean(2)
        for box, width in edges(g, v.mask):
            a, b, c, d = box
            if (
                min(a, c, 192 - b, 192 - d) < 7
                or not v.mask[c - 6 : d + 6, a - 6 : b + 6].all()
            ):
                continue
            # Rotate the top silhouette into this camera's horizontal/depth axes.
            yy, xx = np.where(top.mask)
            u, _, h = (np.c_[xx - 95.5, np.zeros(len(yy)), yy - 95.5] @ v.R.T).T
            support = np.full(192, -np.inf)
            np.maximum.at(support, (u + 95.5).astype(int), h + 0.5)
            lip = float(np.median(support[a:b]))
            if not np.isfinite(lip) or np.mean(abs(support[a:b] - lip) < 1) < 0.7:
                continue
            z = m.render(v.name, 192)[0]
            if not np.isfinite(z[c - 6 : d + 6, a - 6 : b + 6]).all():
                continue
            rim = np.array(
                [np.median(z[c + 5 : d - 5, k]) for k in [a - 5, b + 4]]
                + [np.median(z[k, a + 5 : b - 5]) for k in [c - 5, d + 4]]
            )
            if np.count_nonzero(abs(rim - lip) < 4) < 3:
                continue
            inside = z[c + 6 : d - 6, a + 6 : b - 6]
            if (
                not 3 < lip - np.median(inside) < 14
                or np.percentile(inside, 99) > lip + 1.5
            ):
                continue
            smooth = bool(np.ptp(g[c + 6 : d - 6, a + 6 : b - 6]) < 20)
            if smooth:
                plane = nd.gaussian_filter(inside, 2)
            else:
                # Downweight raised features when estimating slow floor drift.
                weight = np.clip((np.percentile(inside, 60) - inside + 0.1) / 1.1, 0, 1)
                den = nd.gaussian_filter(weight, 5)
                if den.min() < 1e-5:
                    continue
                plane = nd.gaussian_filter(inside * weight, 5) / den
            floor = float(np.median(plane))
            depth = width * (1.9 if smooth else 2.25)
            far = next(o for o in vs if o.R[2] @ v.R[2] < -0.99)
            back = -m.render(far.name, 192)[0][:, ::-1][c:d, a:b]
            if not np.all(min(lip - depth, floor) - back > 12):
                continue
            candidates.append(
                (
                    v,
                    plane,
                    dict(
                        box=box,
                        view=v.name,
                        lip=lip,
                        prior_floor=floor,
                        plain=smooth,
                        assumed_depth=depth,
                        depth_ambiguous=True,
                    ),
                )
            )
    if len(candidates) != 1:
        raise ValueError("No unique supported fillet pair")
    return candidates[0]


def adjust(m, vs, plane, p, scale):
    v = vs[0]
    a, b, c, d = p["box"]
    smooth = p["plain"]
    q = m.vertices @ v.R.T * 96
    x, y, h = q.T
    x = x + 96
    y = 96 - y
    dist = np.minimum.reduce([x - a, b - x, y - c, d - y])
    local = nd.map_coordinates(
        plane, [y - c - 6.5, x - a - 6.5], order=1, mode="nearest"
    )
    w = np.clip((dist + 1.3) / 2.6, 0, 1)
    w = w * w * (3 - 2 * w) * np.clip((h - p["prior_floor"] + 10) / 7, 0, 1)
    relief = np.clip(h - local, -0.3, 4) * (0 if smooth else 0.4)
    shift = w * np.clip(local - p["lip"] + p["assumed_depth"] - relief, -3, 4.5)
    # Without raised details only damp floor curvature away from the wall.
    if smooth:
        shift *= np.clip((dist - 2) / 7, 0, 0.2)
    else:
        shift *= np.clip((dist + 8) / 12, 0.65, 1) * scale
    raw = q.copy()
    raw[:, 2] -= shift
    raw = preserve(q, raw, m.faces, shift != 0)
    raw, _ = guard(m.vertices, raw @ v.R / 96, m.faces)
    return polish(
        m, Mesh(raw, m.faces), vs, 120 if smooth else (90 if scale == 1 else 68)
    )


def refine(m, vs):
    if m.colors is not None:
        raise ValueError("Expected unpainted clay")
    base = Mesh(m.vertices.astype("f").astype(float), m.faces.astype(np.int64))
    try:
        v, plane, p = detect(base, vs)
    except ValueError:
        if len(vs) != 5 or any(o.mask.shape != (192, 192) for o in vs):
            raise
        from dataclasses import replace

        from .partition import restore

        restored = [replace(o, rgb=restore(o.rgb.mean(2))[:, :, None]) for o in vs]
        v, plane, p = detect(base, restored)
        p["restored"] = True
    vs = sorted(vs, key=lambda o: o.name != v.name)
    old = measure(base, vs)
    trials = []
    for scale in [1.0] if p["plain"] else [1.0, 0.75]:
        trial = dict(scale=scale)
        trials.append(trial)
        try:
            obj = adjust(base, vs, plane, p, scale)
            if any((y & ~x).any() for x, y in zip(errors(base, vs), errors(obj, vs))):
                raise ValueError("New mask errors")
            score = measure(obj, vs)
            trial["photo"] = score
            if not score < old:
                raise ValueError("No shading improvement")
        except (ValueError, np.linalg.LinAlgError) as exc:
            trial["reason"] = str(exc)[:180]
            continue
        return obj, dict(
            p, selected=True, photo_before=old, photo_after=score, trials=trials
        )
    return m, dict(p, selected=False, reason="No stable improvement", trials=trials)

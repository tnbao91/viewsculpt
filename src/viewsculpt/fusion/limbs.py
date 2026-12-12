"""Separate repeated narrow limbs by ordering their endpoints in opposing views."""

from collections import Counter
from itertools import permutations

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import linear_sum_assignment

from ..geometry.volume import lifted
from .tracks import runs


def projections(views, axes):
    """Slice rows on axes[0], lateral positions on axes[1], lengths on axes[2]."""
    for i in (1, 2):
        axis = axes[i]
        cameras = [v for v in views if abs(v.R[2, axis])]

        def project(v, a):
            return lifted(a, v.R).transpose(axes).squeeze(axis=i)

        mask = np.logical_and.reduce([project(v, v.mask) for v in cameras])
        depth = np.mean(
            [
                project(v, (v.depth - np.median(v.depth[v.mask])) * v.R[2, axis])
                for v in cameras
            ],
            axis=0,
        )
        yield mask, depth


def shading_order(views, axes, rev, rows, m, w):
    """Use side-to-side intensity differences on long, diverging vertical rods.

    For a nearly round rod with lateral slope s, its two facing normals
    have opposite vertical components proportional to s. The common
    vertical lighting term then changes sign between the two cameras.
    """
    n = len(m)
    if (
        axes[0] != 1
        or len(rows) < n * 0.18
        or any(v.rgb is None or v.normal is None for v in views)
    ):
        return None
    opposition = sorted(
        (v for v in views if v.R[2, axes[1]]), key=lambda v: v.R[2, axes[1]]
    )
    if len(opposition) != 2:
        return None

    def aligned(v):
        return lifted(v.rgb.mean(2), v.R).transpose(axes).squeeze(axis=1)[::rev]

    contrast = aligned(opposition[0]) - aligned(opposition[1])
    values = []
    centers = []
    for j, _ in rows:
        values.append([contrast[j, left:right].mean() for left, right in runs(m[j])])
        centers.append(runs(w[j]).mean(1))
    slope = np.polyfit([j for j, _ in rows], centers, 1)[0]
    divergence = slope[1] - slope[0]
    if abs(divergence) < 0.04:
        return None
    from .clay_math import pooled_light

    try:
        light, _ = pooled_light(
            [(v.normal[v.mask], v.rgb.mean(2)[v.mask]) for v in views]
        )
    except ValueError:
        return None
    if abs(light[1]) < 20:
        return None
    signal = np.asarray(values) * np.sign(divergence * rev * light[1])
    score = np.median(signal, axis=0)
    labels = (score > 0).astype(int)
    if labels.sum() * 2 != len(labels) or np.min(abs(score)) < 2:
        return None
    agreement = float(np.mean(np.sign(signal) == np.sign(score), axis=0).min())
    if agreement < 0.8:
        return None
    return dict(
        groups=labels.tolist(),
        contrast=score.tolist(),
        consistency=agreement,
        divergence=float(divergence),
        vertical_light=float(light[1]),
    )


def route(views):
    """Find repeated two-group or one-to-one matches near a silhouette extremity."""
    n = len(views[0].mask)
    candidates = []
    for axes in permutations(range(3)):
        (m, d), (w, e) = projections(views, axes)
        for rev in [1, -1]:
            a = m[::rev]
            b = w[::rev]
            occupied = np.flatnonzero(a.any(1))
            if not len(occupied):
                continue
            end = int(occupied[-1])
            groups = {}
            matched = {}
            for j in range(end, max(0, end - int(0.30 * n)), -1):
                spans = runs(a[j])
                if len(spans) not in (4, 6, 8):
                    continue
                bands = runs(b[j])
                # Both cameras can resolve each tip. Require repeated agreement
                # on a one-to-one assignment before trusting this case.
                if len(bands) == len(spans) and axes[1] < axes[2]:
                    widths = np.r_[np.diff(bands).ravel(), np.diff(spans).ravel()]
                    if widths.min() >= 2 and widths.max() <= n * 0.10:
                        order, cost = assignment(bands, spans, d[::rev][j], e[::rev][j])
                        if cost < 1:
                            matched.setdefault(len(spans), []).append((j, order))
                    continue
                if len(bands) != 2 or np.max(np.diff(bands)) > n * 0.1:
                    continue
                widths = np.diff(spans)
                if widths.min() < 2 or widths.max() > n * 0.10:
                    continue
                ranks = [np.median(d[::rev][j, left:r]) for left, r in spans]
                groups.setdefault(len(spans), []).append((j, ranks))
            for pairs in matched.values():
                order, freq = Counter(o for _, o in pairs).most_common(1)[0]
                start = next(j for j, o in pairs if o == order)
                if (
                    freq >= n * 0.06
                    and freq >= 0.8 * len(pairs)
                    and end - start <= max(2, n * 0.025)
                ):
                    candidates.append(
                        dict(
                            axes=axes,
                            rev=rev,
                            start=start,
                            end=end,
                            groups=list(order),
                            evidence_rows=freq,
                            agreement=freq / len(pairs),
                            shading=None,
                            matching="one_to_one",
                        )
                    )
            for count, rows in groups.items():
                if len(rows) < n * 0.05 or end - rows[0][0] > max(2, n * 0.025):
                    continue
                # Pairing is decided from multiple sections, never the tip alone.
                scores = np.array([row for _, row in rows])
                if axes[1] == 1:
                    # A single overhead map may shift between disconnected runs.
                    # Rank locally only when there are compact, well-separated pairs.
                    centers = runs(a[rows[0][0]]).mean(1)
                    gaps = np.diff(centers)
                    if min(gaps[1::2]) < 1.5 * max(gaps[::2]):
                        continue
                    scores = scores - np.repeat(
                        scores.reshape(len(rows), -1, 2).mean(2), 2, axis=1
                    )
                levels = np.median(scores, axis=0)
                order = np.argsort(levels)
                k = count // 2
                split = levels[order[k]] - levels[order[k - 1]]
                photo = (
                    shading_order(views, axes, rev, rows, a, b)
                    if split < n * 0.04
                    else None
                )
                if photo is None and split < max(1, n * 0.012):
                    continue
                groups_right = np.zeros(count, int)
                groups_right[order[k:]] = 1
                agreement = np.mean(
                    np.min(scores[:, order[k:]], 1) > np.max(scores[:, order[:k]], 1)
                )
                if photo is None and agreement < 0.75:
                    continue
                candidates.append(
                    dict(
                        axes=axes,
                        rev=rev,
                        start=rows[0][0],
                        end=end,
                        groups=groups_right.tolist()
                        if photo is None
                        else photo["groups"],
                        shading=photo,
                        evidence_rows=len(rows),
                        agreement=float(agreement),
                        separation=float(split),
                    )
                )
    return max(candidates, key=lambda x: x["evidence_rows"], default=None)


def grouped(field, vs, info):
    """Rebuild terminal slices, stopping when both groups join the main body."""
    axes = info["axes"]
    rev = info["rev"]
    ids = np.array(info["groups"])
    a = field.transpose(axes)[::rev]
    n = len(a)
    (m, _), (w, e) = projections(vs, axes)
    m, w = m[::rev], w[::rev]
    end = info["end"]
    result = a.copy()
    X, Z = np.ogrid[:n, :n]
    prior = None
    rows = []
    for j in range(info["start"], -1, -1):
        B = runs(m[j])
        A = runs(w[j])
        if len(B) < 2 or len(A) != 2:
            break
        widths = np.diff(B).ravel()
        lengths = np.diff(A).ravel()
        if max(widths) > n * 0.19 or max(lengths) > n * 0.10:
            break
        centers = B.mean(1) - 0.5
        lateral = A.mean(1) - 0.5
        if prior is None:
            prior = centers.copy()
        # Track terminal intervals, permitting a pair to share one silhouette.
        sel = np.argmin(abs(prior[:, None] - centers), 1)
        if len(np.unique(sel)) != len(B):
            break
        spans = np.bincount(sel)
        if max(spans) > 2:
            break
        new = []
        r = -np.inf
        for i, b in enumerate(sel):
            left, h = B[b]
            z = centers[b]
            width = h - left
            if spans[b] > 1:
                width = min(width * 0.54, max(lengths[ids[i]], width * 0.5))
                z = (
                    left + width * 0.5 - 0.5
                    if i == 0 or sel[i - 1] != b
                    else h - width * 0.5 - 0.5
                )
            x = lateral[ids[i]]
            rx = min(lengths[ids[i]] * 0.5, width * 0.56)
            start, stop = A[ids[i]]
            # Near and far limbs can share one band. A depth step reveals
            # which lateral edge belongs to the limb closer to this camera.
            signal = e[::rev][j, start:stop]
            half = max(1, len(signal) // 3)
            change = np.median(signal[-half:]) - np.median(signal[:half])
            members = np.flatnonzero(ids == ids[i])
            if len(members) == 2 and abs(change) > n * 0.024:
                bias = np.sign(change) * (1 if i == members[-1] else -1)
                rx = min(rx, width * 0.46)
                x += bias * (lengths[ids[i]] * 0.5 - rx)
            rz = width * 0.5
            r = np.maximum(r, (1 - np.hypot((X - x) / rx, (Z - z) / rz)) * min(rx, rz))
            new.append(z)
        if max(abs(prior - new)) > n * 0.035:
            break
        prior = np.array(new)
        result[j] = np.clip(r, -3, 3)
        rows.append(j)
    if len(rows) < n * 0.08:
        raise ValueError("Insufficient continuous limb sections")
    lo, hi = min(rows), max(rows)
    # Continue narrow pairs where the other pair has already joined the body.
    for j in range(lo - 1, max(0, lo - n // 9), -1):
        B = runs(m[j])
        A = runs(w[j])
        if len(B) < 2 or not len(A):
            break
        for left, h in B:
            pair = np.flatnonzero((prior >= left - 2) & (prior < h + 2))
            if len(pair) != 2 or len(set(ids[pair])) != 2 or h - left > n * 0.18:
                continue
            width = (h - left) * 0.48
            r = -np.inf
            for k, i in enumerate(pair):
                z = left + 0.5 * width - 0.5 if k == 0 else h - 0.5 * width - 0.5
                rx = width * 0.41
                x = A[0, 0] + rx - 0.5 if ids[i] == 0 else A[-1, 1] - rx - 0.5
                r = np.maximum(
                    r, (1 - np.hypot((X - x) / rx, (Z - z) / (0.5 * width))) * rx
                )
                prior[i] = z
            band = slice(left, h)
            result[j, :, band] = np.clip(r[:, band], -3, 3)
    region = slice(max(0, lo - n // 9 - 5), lo + 8)
    delta = nd.gaussian_filter(result[region] - a[region], 0.95)
    blend = slice(region.start, lo + 3)
    result[blend] = a[blend] + delta[: blend.stop - blend.start]
    result[hi + 1 :] = -3
    for j in range(hi + 1, end + 1):
        result[j] = np.minimum(
            result[hi], np.where(w[j, :, None] & m[j, None, :], 3, -3)
        )

    result[lo:] = nd.gaussian_filter(result[lo:], 0.6)
    a[:] = result
    info["sections"] = len(rows)


def rebuild(field, vs, info):
    if info.get("matching") == "one_to_one":
        matched(field, vs, info)
    else:
        grouped(field, vs, info)
    for i in range(3):
        np.swapaxes(field, 0, i)[[0, -1]] = -1
    info["coverage"] = {}
    solid = field > 0
    for v in vs:
        i = int(np.argmax(abs(v.R[2])))
        observed = lifted(v.mask, v.R).squeeze(axis=i)
        predicted = solid.any(i)
        score = float((predicted & observed).sum() / (predicted | observed).sum())
        if score < 0.90:
            raise ValueError("Limb fit conflicts with observed silhouette")
        info["coverage"][v.name] = score


def prefer_sparse(previous, candidate, views, penalty):
    """Tie-break only sub-gray-level fits under strong opposing shading evidence."""
    import trimesh

    n = len(views[0].mask)
    delta = float(penalty / sum(v.mask.sum() for v in views))

    def area(obj):
        return float(trimesh.Trimesh(obj.vertices, obj.faces, process=False).area)

    ratio = area(candidate) / area(previous)
    drift = []
    for v in views:
        before = np.isfinite(previous.render(v.name, n)[0])
        after = np.isfinite(candidate.render(v.name, n)[0])
        drift.append(
            float(((after ^ v.mask).sum() - (before ^ v.mask).sum()) / v.mask.sum())
        )
    return dict(
        error_per_pixel=delta,
        area_ratio=ratio,
        mask_drift=drift,
        accepted=bool(0 <= delta < 0.5 and ratio < 0.85 and max(drift) < 0.002),
    )


def scaled(x):
    return (x - x.mean()) / max(1, x.std())


def assignment(a, b, d, e):
    """Cross-check position in either view against depth from its neighbor."""
    x = a.mean(1) - 0.5
    z = b.mean(1) - 0.5
    p = np.array([np.median(d[lo:hi]) for lo, hi in b])
    q = np.array([np.median(e[lo:hi]) for lo, hi in a])
    cost = (scaled(x)[None, :] - scaled(p)[:, None]) ** 2 + (
        scaled(q)[None, :] - scaled(z)[:, None]
    ) ** 2
    ii, jj = linear_sum_assignment(cost)
    return tuple(map(int, jj)), float(cost[ii, jj].mean())


def follow(row, prev):
    """Follow ordered intervals through isolated two-way overlaps."""
    bands = runs(row)
    if not len(bands):
        return None
    centers = bands.mean(1) - 0.5
    nearest = np.argmin(abs(prev[:, None] - centers), 1)
    counts = np.bincount(nearest, minlength=len(bands))
    if min(counts) == 0 or max(counts) > 2:
        return None
    aligned = []
    for i, k in enumerate(nearest):
        lo, hi = bands[k]
        width = hi - lo
        if counts[k] == 1:
            aligned.append((centers[k], width))
        else:
            side = 1 if i and nearest[i - 1] == k else -1
            aligned.append((centers[k] + side * 0.24 * width, width * 0.52))
    out = np.array(aligned)
    if max(out[:, 1]) > 0.1 * len(row) or max(abs(out[:, 0] - prev)) > 0.04 * len(row):
        return None
    return out


def matched(field, views, info):
    axes = info["axes"]
    rev = info["rev"]
    n = len(field)
    (m, _), (w, _) = projections(views, axes)
    m, w = m[::rev], w[::rev]
    a = field.transpose(axes)[::rev]
    start = info["start"]
    order = info["groups"]
    prev_x = runs(w[start]).mean(1) - 0.5
    prev_z = runs(m[start]).mean(1) - 0.5
    x, z = np.ogrid[:n, :n]
    result = a.copy()
    lo = start
    for j in range(start, -1, -1):
        X = follow(w[j], prev_x)
        Z = follow(m[j], prev_z)
        if X is None or Z is None:
            break
        prev_x, prev_z = X[:, 0], Z[:, 0]
        r = -np.inf
        for i, k in enumerate(order):
            cx, wx = X[k]
            cz, wz = Z[i]
            r = np.maximum(
                r,
                (1 - np.hypot((x - cx) * 2 / wx, (z - cz) * 2 / wz))
                * min(wx, wz)
                * 0.5,
            )
        result[j] = np.clip(r, -3, 3)
        lo = j
    if start - lo + 1 < n * 0.08:
        raise ValueError("Too few paired sections")
    j = lo - 1
    # Follow still-isolated limbs briefly past the first merge into the body.
    while j >= max(0, lo - n // 9):
        A = runs(w[j])
        B = runs(m[j])
        if min(len(A), len(B)) < 2:
            break
        for left, right in B:
            near = np.flatnonzero((prev_z >= left - 2) & (prev_z < right + 2))
            if len(near) != 1 or right - left > n * 0.10:
                continue
            i = near[0]
            k = order[i]
            x0 = prev_x[k]
            target = A[np.argmin(abs(A.mean(1) - x0))]
            width = right - left
            cx = np.clip(x0, target[0] + width * 0.4, target[1] - width * 0.4)
            cz = (left + right - 1) / 2
            if abs(cx - x0) > n * 0.04:
                continue
            prev_x[k] = cx
            prev_z[i] = cz
            result[j, :, left:right] = np.clip(
                width * 0.5 - np.hypot(x - cx, z[:, left:right] - cz), -3, 3
            )
        j -= 1
    result[start + 1 :] = -3
    for j in range(start + 1, info["end"] + 1):
        result[j] = np.minimum(
            result[start], np.where(w[j, :, None] & m[j, None, :], 3, -3)
        )
    a[:] = a + nd.gaussian_filter(result - a, 0.83)
    info["sections"] = start - lo + 1

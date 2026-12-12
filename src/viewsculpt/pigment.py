"""Estimate relative reflectance across color boundaries under diffuse light."""

from dataclasses import replace

import numpy as np
from scipy import ndimage as nd


def palette(colors):
    # Find compact clusters in normalized RGB. Leave gradients unassigned.
    free = np.ones(len(colors), bool)
    labels = np.full(len(colors), -1, int)
    centers = []
    for i in range(8):
        if free.sum() < 18:
            break
        ids = np.flatnonzero(free)
        q = np.rint(colors[ids, :2] * 16).astype(int)
        loc = q[:, 0] * 64 + q[:, 1]
        mode = np.bincount(loc).argmax()
        seed = np.median(colors[ids[loc == mode]], axis=0)
        members = ids[np.max(abs(colors[ids] - seed), axis=1) < 0.055]
        if len(members) < 18:
            break
        centers.append(np.median(colors[members], axis=0))
        labels[members] = i
        free[members] = False
    return labels, np.array(centers)


def transitions(view, label):
    gray = np.log(np.maximum(1, view.rgb.mean(2)))
    inner = nd.binary_erosion(view.mask)
    for axis in [0, 1]:
        a = label.swapaxes(axis, 0)
        b = gray.swapaxes(axis, 0)
        mask = inner.swapaxes(axis, 0)
        y, x = np.where(
            (a[1:] != a[:-1]) & (a[:-1] >= 0) & (a[1:] >= 0) & mask[:-1] & mask[1:]
        )
        first, second = a[y, x], a[y + 1, x]
        # Extrapolate smooth shading across the transition using both slopes.
        left = b[y, x] - b[y - 1, x]
        right = b[y + 2, x] - b[y + 1, x]
        extrap = (
            (a[y - 1, x] == first)
            & (a[y + 2, x] == second)
            & (abs(left) < 0.1)
            & (abs(right) < 0.1)
        )
        step = b[y + 1, x] - b[y, x] - np.where(extrap, 0.5 * (left + right), 0)
        yield first, second, step


def compact(views):
    report = dict(changed=0, edges=[])
    rgb = np.concatenate([v.rgb[v.mask] for v in views]).astype(float)
    chrom = rgb / np.maximum(1, rgb.mean(1, keepdims=True))
    indices, centers = palette(chrom)
    if len(centers) < 2 or np.mean(indices == 0) < 0.5 or np.mean(indices < 0) > 0.005:
        report["reason"] = "No dominant compact palette"
        return views, report
    labels = []
    start = 0
    for v in views:
        ids = np.full(v.mask.shape, -1, int)
        end = start + int(v.mask.sum())
        ids[v.mask] = indices[start:end]
        start = end
        labels.append(ids)
    p, q, d = [
        np.concatenate(parts)
        for parts in zip(
            *(
                row
                for v, a in zip(views, labels, strict=True)
                for row in transitions(v, a)
            ),
            strict=True,
        )
    ]
    edges = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            if np.max(abs(centers[i] - centers[j])) < 0.14:
                continue
            values = np.r_[d[(p == i) & (q == j)], -d[(p == j) & (q == i)]]
            if len(values) < 16:
                continue
            delta = float(np.median(values))
            mad = float(np.median(abs(values - delta)))
            if mad > 0.045 or abs(delta) > 1.65:
                continue
            edges.append((i, j, delta, len(values)))
            report["edges"].append(
                dict(pair=[i, j], samples=len(values), log_ratio=delta, mad=mad)
            )
    # Relative log reflectances are defined up to the dominant material.
    known = {0}
    for _ in centers:
        for i, j, _, _ in edges:
            if i in known or j in known:
                known.update([i, j])
    if len(known) != len(centers):
        report["reason"] = "Insufficient consistent boundaries"
        return views, report
    rows = []
    for i, j, delta, count in edges:
        row = np.zeros(len(centers) + 1)
        row[i], row[j], row[-1] = -1, 1, delta
        rows.append(row[1:] * np.sqrt(count))
    A = np.array(rows)
    fit = np.linalg.lstsq(A[:, :-1], A[:, -1], rcond=None)[0]
    gains = np.exp(-np.r_[0, fit])
    if np.max(abs(fit)) > 1.65 or any(
        abs(np.log(gains[i] / gains[j]) - delta) > 0.06 for i, j, delta, _ in edges
    ):
        report["reason"] = "Inconsistent relative reflectance"
        return views, report
    result = []
    for v, label in zip(views, labels, strict=True):
        m = label > 0
        if not m.any():
            result.append(v)
            continue
        scaled = v.rgb[m].mean(1) * gains[label[m]]
        adjusted = scaled[:, None] * centers[0]
        if np.mean(adjusted.max(1) > 257) > 0.01:
            report["reason"] = "Excessive clipping"
            return views, report
        a = v.rgb.copy()
        a[m] = np.rint(adjusted.clip(0, 255))
        result.append(replace(v, rgb=a))
    report.update(changed=int((indices > 0).sum()), gains=gains.tolist())
    return result, report


def mix(vs):
    """Recover lightness at mixed pixels using one slope per pigment hue.

    Mixing a fixed pigment with the base changes RGB along a line. Fit
    the brightness change against distance from the base chromaticity
    across nearby pixels, rejecting gradients with inconsistent slopes.
    """
    report = dict(changed=0)
    colors = np.concatenate([v.rgb[v.mask] for v in vs]).astype(float)
    chrom = colors / np.maximum(1, colors.mean(1, keepdims=True))
    base = np.median(chrom, axis=0)
    neutral = abs(chrom - base).max(1) < 0.065
    if neutral.mean() < 0.55 or (~neutral).sum() < 18:
        return vs, report
    base = np.median(chrom[neutral], axis=0)

    def axes(rgb):
        amount = rgb.mean(-1)
        delta = rgb - amount[..., None] * base
        norm = np.linalg.norm(delta, axis=-1)
        return amount, norm, delta / np.maximum(1, norm[..., None])

    gray, norm, dirs = axes(colors)
    free = norm > 0.20 * gray + 3
    bands = []
    for _ in range(4):
        if free.sum() < 18:
            break
        u = dirs[free]
        hist = np.rint(u[:, :2] * 12 + 12).astype(int)
        ix = hist[:, 0] * 32 + hist[:, 1]
        peak = np.median(u[ix == np.bincount(ix).argmax()], axis=0)
        members = (dirs @ peak > 0.97) & free
        if members.sum() < 18:
            break
        direction = np.median(dirs[members], axis=0)
        direction /= np.linalg.norm(direction)
        bands.append(direction)
        free[members] = False
    if not bands or free.mean() > 0.002:
        return vs, report

    def samples(rgb):
        t, amp, vec = axes(rgb)
        dots = vec @ np.stack(bands, axis=1)
        label = np.argmax(dots, axis=-1)
        valid = (dots.max(-1) > 0.94) & (amp > 0.025 * t + 2)
        shade = np.where(valid, amp, 0.0)
        return t, shade, label

    slopes = []
    for j in range(len(bands)):
        steps = []
        for v in vs:
            t, s, lbl = samples(v.rgb.astype(float))
            valid = nd.binary_erosion(v.mask) & ((s == 0) | (lbl == j))
            for axis in (0, 1):
                a, b, m = [x.swapaxes(axis, 0) for x in (t, s, valid)]
                for gap in (1, 3, 5):
                    dx = b[gap:] - b[:-gap]
                    dy = a[gap:] - a[:-gap]
                    use = m[gap:] & m[:-gap] & (abs(dx) > 16)
                    steps.append(-dy[use] / dx[use])
        slopes_j = np.concatenate(steps)
        if len(slopes_j) < 48:
            return vs, report
        val = np.median(slopes_j)
        mad = np.median(abs(slopes_j - val))
        if abs(val) > 2.5 or mad > 0.15 or mad > 0.33 * abs(val):
            return vs, report
        slopes.append(float(val))
    report["slopes"] = slopes
    result = []
    for v in vs:
        a = v.rgb.astype(float)
        t, s, lbl = samples(a)
        m = (s > 0) & v.mask
        if not m.any():
            result.append(v)
            continue
        y = t[m] + s[m] * np.array(slopes)[lbl[m]]
        if np.mean((y < 0) | (y > 258)) > 0.005:
            return vs, report
        a[m] = y[:, None] * base
        result.append(replace(v, rgb=np.rint(a.clip(0, 255)).astype("uint8")))
    report["changed"] = int(
        sum(np.any(v.rgb != o.rgb, 2).sum() for v, o in zip(vs, result, strict=True))
    )
    return result, report


def separate(views):
    """Return geometry-only colors with the original masks and supplied maps."""
    if any(
        not np.isfinite(v.rgb).all() or v.rgb.min() < 0 or v.rgb.max() > 255
        for v in views
    ):
        raise ValueError("Paint separation expects RGB values in [0,255]")
    result, report = compact(views)
    if report["changed"]:
        report["method"] = "palette"
    elif report["reason"] in (
        "No dominant compact palette",
        "Insufficient consistent boundaries",
    ):
        alt, trial = mix(views)
        if trial["changed"]:
            return alt, dict(**trial, method="mixture", palette_reason=report["reason"])
    return result, report


def relative_views(original, geometry):
    """Estimate relative RGB in image space at a nominal base level of 180."""
    result = []
    for v, g in zip(original, geometry, strict=True):
        level = np.maximum(g.rgb.mean(2, keepdims=True), 10)
        result.append(replace(v, rgb=np.clip(v.rgb * 180.0 / level, 0, 255)))
    return result

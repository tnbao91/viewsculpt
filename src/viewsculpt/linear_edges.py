"""Subpixel boundaries for long straight, inclined silhouette segments."""

import numpy as np


def segments(mask):
    # Follow the first inside pixel of each interval in adjacent columns.
    # Only accept a unique successor within one pixel.
    ys, xs = np.where(mask[1:] & ~mask[:-1])
    y = ys.astype(int) + 1
    idx = np.full(mask.shape, -1, dtype=int)
    idx[y, xs] = np.arange(len(y))
    next_ids = idx[
        (y[:, None] + np.arange(-1, 2)).clip(0, len(mask) - 1),
        np.minimum(xs[:, None] + 1, mask.shape[1] - 1),
    ]
    follow = np.where(
        ((next_ids >= 0).sum(1) == 1) & (xs < mask.shape[1] - 1), next_ids.max(1), -1
    )
    count = np.bincount(follow[follow >= 0], minlength=len(y))
    if not len(y):
        return
    follow[count[follow] > 1] = -1
    length = max(26, round(mask.shape[1] * 0.16))
    for start in np.flatnonzero(count != 1):
        ids = []
        while start != -1:
            ids.append(start)
            start = follow[start]
        if len(ids) < length:
            continue
        xx, yy = xs[ids], y[ids]
        # The fitted line must explain the staircase within raster
        # quantization, and cross several different pixel boundaries.
        for left in range(0, len(ids) - length + 1, max(1, length // 4)):
            if np.ptp(yy[left : left + length]) < 2:
                continue
            stop = left + length
            best = None
            while stop <= len(ids):
                x = xx[left:stop]
                levels = yy[left:stop]
                dx = x - x.mean()
                slope = (dx @ levels) / (dx @ dx)
                intercept = levels.mean() - 0.5 - slope * x.mean()
                residual = slope * x + intercept - levels + 0.5
                if abs(residual).max() > 0.56:
                    break
                if np.ptp(levels) >= 3 and 0.025 < abs(slope) < 0.91:
                    best = x, levels, residual
                if stop == len(ids):
                    break
                stop = min(stop + max(2, length // 3), len(ids))
            if best is not None:
                yield best
                if stop == len(ids) and best[0][-1] == xx[-1]:
                    break


def correct(dist, mask):
    n = len(mask)
    for turns in range(4):
        a = np.rot90(dist, turns)
        b = np.rot90(mask, turns)
        used = np.zeros_like(b)
        for x, y, residual in segments(b):
            if used[y, x].mean() > 0.55:
                continue
            used[y, x] = True
            # Preserve the sign exactly. Near corners and small adjacent
            # components, retain the original distance.
            for k in range(-3, 3):
                rows = y + k
                ok = (rows >= 0) & (rows < n)
                r = rows[ok]
                c = x[ok]
                source = a[r, c]
                target = k + 0.5 - residual[ok].clip(-0.48, 0.48)
                select = (source * target > 0) & (abs(source - target) < 0.9)
                a[r[select], c[select]] = target[select]
    return dist


def plain(mask, rgb):
    """Reject holes, curved contours and detail on broad faces."""
    from scipy import ndimage as nd
    from skimage.measure import approximate_polygon, find_contours

    if not mask.any() or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return False
    contours = find_contours(mask, 0.5)
    if len(contours) != 1 or len(approximate_polygon(contours[0], 1.35)) > 7:
        return False
    if np.any(np.diff(mask.astype(int), axis=0).clip(min=0).sum(0) > 1) or np.any(
        np.diff(mask.astype(int), axis=1).clip(min=0).sum(1) > 1
    ):
        return False
    if mask.sum() < 0.18 * mask.size:
        return True
    interior = nd.binary_erosion(mask, iterations=5)
    gray = rgb.max(2).astype(float)
    hf = abs(gray - nd.gaussian_filter(gray, 1))
    return bool(interior.any() and np.quantile(hf[interior], 0.99) < 5)


def eligible(views):
    """Gate a linear fit on orthographic support and smooth appearance."""
    from .paired_posts import trace
    from .rim_depth import frames

    n = len(views[0].mask)
    by = {v.name: v for v in views}
    # The isolated upper panel of a rectilinear assembly is flat.
    # Require a sustained slope in the intervening lower component.
    for _, group, start, cut, width in frames(views):
        if np.ptp(group[0].mask[start:cut].sum(1)) > 2:
            continue
        proposal = trace(group, cut, width)
        if proposal is None:
            continue
        paths = proposal[0]
        if any(
            len(x) > 0.4 * width and abs(np.median(y) - min(paths)) < 0.05 * width
            for x, y, _ in segments(group[1].mask)
        ):
            return "assembly"
    regions = []
    for k in ("front", "left", "top"):
        v = by[k]
        if not plain(v.mask, v.rgb):
            return
        y, x = np.nonzero(v.mask)
        fill = len(y) / ((np.ptp(x) + 1) * (np.ptp(y) + 1))
        if fill < 0.995:
            regions.append(v.mask)
    if len(regions) not in (1, 2):
        return
    if any(not plain(by[k].mask, by[k].rgb) for k in ("back", "right")):
        return
    for mask in regions:
        if not any(
            len(x) > 0.35 * n
            for i in range(4)
            for x, _, _ in segments(np.rot90(mask, i))
        ):
            return
    return "solid"

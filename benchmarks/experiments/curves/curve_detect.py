"""Detect sparse bilateral ridges from orthographic grayscale input."""

import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def highpass(view):
    a = view.rgb.mean(2)
    return (a - nd.median_filter(a, 5)) * nd.binary_erosion(view.mask, iterations=2)


def axis(h):
    w = np.minimum(1, abs(h) / 35)
    c = fftconvolve(w, w, axes=1).sum(0)
    i = np.argmax(c)
    if c[i] < 1e-8 or i == 0 or i == len(c) - 1:
        return (len(h) - 1) / 2, 0.0
    den = 2 * (c[i - 1] - 2 * c[i] + c[i + 1])
    delta = (c[i - 1] - c[i + 1]) / den if abs(den) > 1e-8 else 0.0
    return (i + delta) / 2, c[i] / np.sum(w * w)


def groups(view, threshold=19, gap=2.45, *, offset=0, exclude=None):
    h = highpass(view)
    center, conf = axis(h)
    if exclude is not None:
        h[exclude] = 0
    center += offset
    i = round(2 * center)
    cols = np.arange(max(0, i - len(h) + 1), i // 2 + 1)
    peak = np.maximum(abs(h[:, cols]), abs(h[:, i - cols]))
    y, x = np.where(peak >= threshold)
    pts = np.column_stack([cols[x], y])
    tree = cKDTree(pts)
    n, labels = connected_components(
        tree.sparse_distance_matrix(tree, gap, output_type="coo_matrix")
    )
    return (
        center,
        conf,
        [pts[labels == j] for j in range(n) if (labels == j).sum() >= 7],
    )


def seeds(src, views, threshold=19, gap=2.45, *, offset=0, exclude=None):
    view = views[0]
    size = len(view.mask)
    center, conf, clusters = groups(
        view, threshold, gap, offset=offset, exclude=exclude
    )
    if conf < 0.35:
        return
    z = src.render("front", size)[0] + (size - 1) / 2
    for p in clusters:
        width, height = np.ptp(p, axis=0)
        if (
            width < 9
            or width > size * 0.16
            or height > width * 0.75
            or len(p) > 2.6 * width
        ):
            continue
        x, y = p.T
        d = (z[y, x] + z[y, round(center * 2) - x]) * 0.5
        if np.isfinite(d).sum() < 7:
            continue
        keep = np.isfinite(d) & (abs(d - np.median(d[np.isfinite(d)])) < width * 0.95)
        if keep.sum() < 7:
            continue
        x, y, d = x[keep], y[keep], d[keep]
        if np.ptp(x) < 8 or len(np.unique(x)) < 5:
            continue
        t = (x - x.min()) / np.ptp(x)
        nodes = np.linspace(0, 1, 5)
        central = center - max(x) < 1.5
        if central:
            phi = np.pi * (1 - nodes)
            xx = x.min() + (max(x) - x.min()) * (1 + np.cos(phi)) / 2
            yy = np.min(y) + 0.9 + (np.ptp(y) - 1.2) * np.sin(phi)
        else:
            xx = np.linspace(x.min(), x.max(), 5)
            yy = np.polyval(np.polyfit(t, y, 2), nodes)
        zz = np.polyval(np.polyfit(t, d, 2), (xx - x.min()) / np.ptp(x)) + 0.55
        yield center, np.column_stack([xx, yy, zz])


def proposals(src, views):
    covered = []
    for threshold, gap in [(19, 2.45), (11, 3.2)]:
        for center, p in seeds(src, views, threshold, gap):
            path = p[:, :2]
            if any(np.median(cKDTree(old).query(path)[0]) < 3 for old in covered):
                continue
            covered.append(path)
            yield center, p

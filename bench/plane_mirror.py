"""Test local agreement before using a reflected virtual light."""

import numpy as np
from scipy import ndimage as nd


def reflect(m, view, light):
    z, n = m.render(view.name, 192)
    mask = view.mask & np.isfinite(z)
    width = mask.shape[1]
    active = mask.sum(1) > width * 0.26
    if active.sum() < 25:
        return None
    center = (
        np.argmax(view.mask, axis=1) + width - 1 - np.argmax(view.mask[:, ::-1], axis=1)
    )
    counts = np.bincount(center[active], minlength=2 * width)
    axis = counts.argmax()
    if counts[axis] < active.sum() * 0.27:
        return None
    x = axis - np.arange(width)
    inside = (x >= 0) & (x < width)
    cols = np.clip(x, 0, width - 1)
    both = mask & mask[:, cols] & inside
    depth = np.where(mask, z, 0.0)
    overlap = both & (abs(depth - depth[:, cols]) < 3.5)
    if overlap.sum() < 0.44 * mask.sum():
        return None
    flip = np.array([-1, 1, 1, 1])
    lit, dark = [g * flip for g in light[view.name]]
    gray = view.rgb.mean(2)[:, cols].copy()
    predict = np.maximum(n @ lit[:3] + lit[3], n @ dark[:3] + dark[3])
    agreement = (n * n[:, cols] * flip[:3]).sum(2)
    good = overlap & (agreement > 0.83) & (abs(predict - gray) < 26)
    coverage = nd.uniform_filter(good.astype(float), 7)
    region = (coverage > 0.53) & overlap & (agreement > 0.36) & nd.binary_erosion(both)
    if region.sum() < 500:
        return None
    return (view.R, gray, region, lit, dark)

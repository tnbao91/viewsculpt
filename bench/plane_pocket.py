"""Infer uniform rectangular regions and test inset borders from the surrounding image."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares


def blocks(m, view):
    z, n = m.render(view.name, 192)
    gray = view.rgb.mean(2)
    keep = nd.binary_erosion(view.mask) & np.isfinite(z)
    smooth = nd.maximum_filter(gray, 3) - nd.minimum_filter(gray, 3) < 1
    labels, _ = nd.label(keep & smooth)
    for i in np.argsort(np.bincount(labels.ravel())[1:])[::-1] + 1:
        y, x = np.where(labels == i)
        if len(x) < 140:
            break
        left, r, b, t = x.min(), x.max(), y.min(), y.max()
        if min(r - left, t - b) < 9 or len(x) < 0.84 * (r - left + 1) * (t - b + 1):
            continue
        u, v = (left + r) * 0.5, (b + t) * 0.5
        A = np.c_[x - u, v - y, np.ones(len(x))]
        d = z[y, x]
        p = least_squares(
            lambda q: A @ q - d, [0.0, 0.0, np.median(d)], loss="soft_l1", f_scale=0.4
        ).x
        if np.percentile(abs(A @ p - d), 90) > 1.5 or np.linalg.norm(p[:2]) > 0.55:
            continue
        if abs(p[0]) < 0.055:
            p[0] = 0.0
        if abs(p[1]) < 0.055:
            p[1] = 0.0
        yield (
            np.array([u, v, (r - left + 1) * 0.5, (t - b + 1) * 0.5, *p]),
            float(np.median(gray[y, x])),
        )


def profiles(m, view, block):
    u, v, w, h, s, t, d = block
    z = m.render(view.name, 192)[0]
    y, x = np.indices(z.shape)
    z = z - d - s * (x - u) - t * (v - y)
    gray = view.rgb.mean(2)
    samples = []
    for axis in [0, 1]:
        for sign in [-1, 1]:
            a, b = (x - u, y - v) if not axis else (y - v, x - u)
            r, k = (w, h) if not axis else (h, w)
            stripe = (abs(b) < k * 0.6) & np.isfinite(z) & view.mask
            vals = []
            for i in range(13):
                sel = stripe & (abs(sign * a - r + 0.5 - i) < 0.25)
                vals.append(
                    [np.median(g[sel]) if sel.any() else np.nan for g in (gray, z)]
                )
            samples.append(vals)
    return np.array(samples)


if __name__ == "__main__":
    from plane_eval import get

    for tag in ["radio", "console", "robot"]:
        m, v, lighting, _ = get(tag)
        for block, c in blocks(m, v[0]):
            print(tag, block.round(2), round(c, 1))
            data = profiles(m, v[0], block)
            print(data[:, :, 0].round(0), data[:, :, 1].round(1))

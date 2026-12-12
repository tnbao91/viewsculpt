"""Distinguish two overlapping cylindrical supports from a single wider support."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..fusion.tracks import runs


@lru_cache(maxsize=12)
def library(w):
    """Normalized Lambertian profiles under different light angles and blur."""
    x = np.arange(w) + 0.5
    rows = []
    for sign in (-1, 1, 0):
        for d in np.arange(w / 2 + 0.5, 0.84 * w, 0.5) if sign else [w]:
            edge = d if sign > 0 else w - d
            c = np.where(x < edge, d / 2, w - d / 2)
            u = (x - c) / (d / 2)
            z = np.sqrt(np.maximum(0, 1 - u * u))
            for direction in np.linspace(-1.25, 1.25, 21):
                y = np.maximum(0, u * np.sin(direction) + z * np.cos(direction))
                for blur in (0, 1):
                    q = gaussian_filter1d(y, blur, mode="nearest") if blur else y
                    rows.append((sign, d, q))
    s, d, y = map(np.asarray, zip(*rows))
    y = y - y.mean(1, keepdims=True)
    return s, d, y / np.maximum(0.00001, np.linalg.norm(y, axis=1, keepdims=True))


def profile(vs, start, end):
    """Fit on half the shaft and predict the other half. Check both directions."""
    if end - start < 12:
        raise ValueError("Insufficient shaft height")
    out = []
    for v in vs:
        if v.name == "top":
            continue
        a, b = start + (end - start) // 6, end - (end - start) // 6
        spans = runs(v.mask[::-1][(a + b) // 2])
        if len(spans) != 2:
            raise ValueError("irregular")
        for lo, hi in spans:
            if not 12 <= hi - lo <= 56:
                raise ValueError("width")
            signs, d, lib = library(hi - lo)
            patch = v.rgb[::-1][a:b, lo:hi].astype(float).mean(2)
            halves = np.array_split(patch, 2)
            for train, test in (halves, halves[::-1]):
                y = np.median(train, axis=0)
                if y.std() < 7:
                    raise ValueError("unlit")
                y -= y.mean()
                z = np.median(test, axis=0)
                z -= z.mean()
                if z.std() < 7:
                    raise ValueError("unlit")
                corr = lib @ y
                ids = np.array(
                    [np.argmax(corr - (signs != s) * 1e6) for s in (-1, 1, 0)]
                )
                err = np.linalg.norm(
                    z[None, :] - lib[ids] * corr[ids, None], axis=1
                ) / np.linalg.norm(z)
                out.append([*err, *d[ids[:2]]])
    if len(out) != 16:
        raise ValueError("Four side views required")
    # The same fit must beat the opposite order and a single cylinder.
    data = np.array(out)
    q = data[:, :3].mean(0)
    idx = np.argmin(q)
    if (
        idx == 2
        or q[idx] > 0.32
        or q[idx] > 0.72 * min(q[2], q[1 - idx])
        or np.ptp(data[:, idx + 3]) > 2.5
    ):
        raise ValueError(f"weak held-out gain {q}")
    if (data[:, idx] > data[:, 1 - idx] + 0.04).any():
        raise ValueError("inconsistent cameras")
    return (
        float(np.median(data[:, idx + 3])),
        2 * idx - 1,
        (data[:, 0] - data[:, 1]).reshape(8, 2).mean(1).tolist(),
    )

"""Experimental order inference by fitting one shared lighting profile to both legs."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from viewsculpt.tracks import runs


@lru_cache(maxsize=64)
def library(w):
    x = np.arange(w) + 0.5
    rows = []
    for sign in (-1, 1):
        for d in np.arange(w / 2 + 0.5, 0.84 * w, 0.5):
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
    results = []
    for v in vs:
        if v.name == "top":
            continue
        a, b = start + (end - start) // 3, end - (end - start) // 5
        spans = runs(v.mask[::-1][(a + b) // 2])
        if len(spans) != 2:
            raise ValueError("count")
        for lo, hi in spans:
            if not 12 <= hi - lo <= 56:
                raise ValueError("width")
            y = np.median(v.rgb[::-1][a:b, lo:hi].astype(float).mean(2), axis=0)
            if y.std() < 7:
                raise ValueError("unlit")
            y -= y.mean()
            signs, d, lib = library(hi - lo)
            score = lib @ (y / np.linalg.norm(y))
            left, right = [np.argmax(score - (signs != s) * 4) for s in [-1, 1]]
            results.append([score[left], score[right], d[left], d[right]])
    v = np.array(results)
    gap = v[:, 1] - v[:, 0]
    sign = np.sign(gap.mean())
    idx = int(sign > 0)
    if (
        np.mean(gap * sign) < 0.05
        or (gap * sign < -0.02).any()
        or np.mean(v[:, idx]) < 0.94
    ):
        raise ValueError("uncertain")
    if np.ptp(v[:, 2 + idx]) > 2.5:
        raise ValueError("diameter")
    return float(np.median(v[:, 2 + idx])), sign, gap.tolist()

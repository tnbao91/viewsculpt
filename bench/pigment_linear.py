"""Estimate a global linear RGB projection with robust gradient matching."""

from dataclasses import replace

import numpy as np
from pigment_stress import out, run
from scipy import ndimage as nd


def linear(vs):
    report = dict(changed=0)
    colors = np.concatenate([v.rgb[v.mask] for v in vs]).astype(float)
    chrom = colors / np.maximum(1, colors.mean(1, keepdims=True))
    base = np.median(chrom, axis=0)
    neutral = abs(chrom - base).max(1) < 0.065
    if neutral.mean() < 0.55 or (abs(chrom - base).max(1) > 0.18).sum() < 18:
        return vs, report
    base = np.median(chrom[neutral], axis=0)
    rows = []
    for v in vs:
        mask = nd.binary_erosion(v.mask)
        rgb = v.rgb.astype(float)
        c = rgb / np.maximum(1, rgb.mean(2, keepdims=True))
        for axis in (0, 1):
            a = rgb.swapaxes(axis, 0)
            b = c.swapaxes(axis, 0)
            m = mask.swapaxes(axis, 0)
            for gap in (1, 3, 5):
                t = np.max(abs(b[gap:] - b[:-gap]), axis=2)
                k = (t > 0.18) & m[gap:] & m[:-gap]
                rows.append((a[gap:] - a[:-gap])[k])
    D = np.vstack(rows)
    if len(D) < 48:
        return vs, report
    weights = np.ones(len(D))
    for _ in range(8):
        w = np.linalg.solve((D.T * weights) @ D + np.eye(3) * len(D) * 3, base)
        w /= w @ base
        weights = 1 / (1 + ((D @ w) / 6) ** 2)
    report.update(
        projection=w.tolist(),
        norm=float(np.linalg.norm(w)),
        residual=float(np.median(abs(D @ w))),
    )
    if (
        report["norm"] > 3
        or report["residual"] > 6
        or report["residual"] > 0.25 * np.median(abs(D.mean(1)))
    ):
        return vs, report
    out = []
    for v in vs:
        a = v.rgb.astype(float)
        c = a / np.maximum(1, a.mean(2, keepdims=True))
        blend = np.clip((np.max(abs(c - base), axis=2) - 0.012) / 0.06, 0, 1)
        k = (blend > 0) & v.mask
        target = (a[k] @ w)[:, None] * base
        if np.any((target < 0) | (target > 260)):
            return vs, report
        a[k] += blend[k, None] * (target - a[k])
        out.append(replace(v, rgb=np.rint(a.clip(0, 255)).astype("uint8")))
    report["changed"] = int(
        sum(np.any(v.rgb != o.rgb, 2).sum() for v, o in zip(vs, out, strict=True))
    )
    return out, report


if __name__ == "__main__":
    run(linear, out / "linear.csv")

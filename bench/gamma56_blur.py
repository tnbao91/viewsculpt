"""Recover a discrete PSF from the dark-to-light jump of a cast shadow."""

import csv
import sys

import numpy as np
from edge49_review import save
from gamma56_eval import inputs, root
from scipy.ndimage import gaussian_filter

from viewsculpt import prepare
from viewsculpt.shadow_depth import bounds, fit, response


def restore(g, mask):
    a, b, c, d = bounds(mask)
    mid = (c + d) // 2
    row = np.median(g[mid - 12 : mid + 12, a:b], axis=0)
    if row[-10:].max() > row[:10].max():
        row = row[::-1]
    flat = np.median(row[10:17])
    lo = row.min()
    if flat - lo < 25:
        return g, 0
    i = 12 + np.argmin(row[12 : len(row) // 2])
    lit = np.flatnonzero(row[i:] > (flat + lo) / 2)
    if not len(lit):
        return g, 0
    k = i + lit[0]
    peak = (row[k] - row[k - 1]) / (flat - lo)
    if not 0.42 < peak < 0.87 or k - i < 2 or k > len(row) // 2:
        return g, 0
    sigma = 1 / (np.sqrt(2 * np.pi) * peak)
    padded = np.pad(g, 12, mode="edge")
    u = np.zeros_like(padded)
    u[0, 0] = 1
    f = np.fft.rfft2(gaussian_filter(u, sigma, mode="wrap"))
    out = np.fft.irfft2(np.fft.rfft2(padded) * f / (f * f + 0.003))[12:-12, 12:-12]
    return out.clip(0, 255), sigma


def run(folder):
    rows = []
    for r in csv.DictReader((folder / "truth.csv").open()):
        vs = prepare(inputs(folder / r["id"], "srgb"), 192, aligned=True)
        v = vs[0]
        for blur in [0, 0.45, 0.55, 0.65, 0.75, 0.85, 1]:
            g = gaussian_filter(v.rgb.mean(2), blur)
            for method in ["base", "restored"]:
                y, s = restore(g, v.mask) if method == "restored" else (g, 0)
                row = dict(
                    id=r["id"],
                    count=r["count"],
                    blur=blur,
                    method=method,
                    sigma=s,
                    err="",
                    detected="",
                    status="ok",
                )
                try:
                    z, info = response(y, v.mask, "auto")
                    box, parts, lip, depth, h = fit(vs, z)
                    row.update(err=abs(depth - float(r["depth"])), detected=len(parts))
                except (ValueError, IndexError) as e:
                    row["status"] = str(e)
                rows.append(row)
    save(folder / "blur.csv", rows)
    for blur in [0, 0.45, 0.55, 0.65, 0.75, 0.85, 1]:
        for method in ["base", "restored"]:
            sub = [
                r
                for r in rows
                if r["blur"] == blur and r["method"] == method and r["status"] == "ok"
            ]
            print(
                blur,
                method,
                len(sub),
                [r["id"] for r in sub if int(r["count"]) != r["detected"]],
                round(np.mean([r["err"] for r in sub]), 3) if sub else "-",
            )


if __name__ == "__main__":
    run(root.parent / "gamma56" / sys.argv[1])

"""Counterfactual for color leaking into geometry. Not in the released wheel."""

import os
from dataclasses import replace

import numpy as np
from freeform import Mesh, review, samples, verify
from groove_cases import fixture, out, painted
from research_geometry import reconstruct
from research_maps import predict
from scipy import ndimage as nd

from audit import plot


def neutralize(v, preserve=False):
    a = v.rgb.copy()
    chrom = a / np.maximum(a.mean(2, keepdims=True), 1)
    base = np.median(chrom[v.mask], axis=0)
    mark = (abs(chrom - base).max(2) > 0.18) & v.mask
    if mark.sum() > 0.1 * v.mask.sum():
        return v
    labels, count = nd.label(mark)
    for i in range(1, count + 1):
        m = labels == i
        surroundings = nd.binary_dilation(m, iterations=3) & ~m
        if m.sum() < 18 or not v.mask[surroundings].all():
            continue
        band = a[surroundings]
        color = np.median(band, axis=0)
        if np.percentile(abs(band - color), 95) < 4:
            if not preserve:
                a[m] = color
                continue
            # Preserve shading within regions of coherent chromaticity.
            # A tiny uniform accent touching a different pigment is unreliable.
            values = a[m].astype(float)
            shade = values.mean(axis=1)
            normalized = chrom[m]
            median = np.median(normalized, axis=0)
            main = abs(normalized - median).max(axis=1) < 0.035
            if main.sum() < 0.7 * len(main):
                continue
            gain = shade / np.maximum(1, np.median(shade[main]))
            gain[~main] = 1
            a[m] = np.rint(np.clip(color * gain[:, None], 0, 255))
    return replace(v, rgb=a, normal=None, depth=None)


if __name__ == "__main__":
    ref = fixture("paint")
    views = painted(ref)
    vs = [neutralize(v) for v in views]
    print(
        [np.any(a.rgb != b.rgb, 2).sum() for a, b in zip(views, vs, strict=True)],
        flush=True,
    )
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    result = reconstruct(vs, aligned=True, size=192, fusion="clay")
    m = Mesh.load(result.save(out / "neutral.glb"))
    print(verify(m, None), review(m, dict(samples(ref))), flush=True)
    plot(
        "relief19/release/color.png",
        {
            "Reference": ref,
            "audit.19": Mesh.load(out / "relief19-paint.glb"),
            "Experiment": m,
        },
        ["front", 37, 65, -45],
        True,
    )

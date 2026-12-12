"""Evaluate bounded vertex sharpening in a linear-light rasterizer."""

import csv

import numpy as np
from pigment_cases import Mesh, images, out, photo, shape
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter

from viewsculpt.mesh import raster, rotation
from viewsculpt.unlit import _LINEAR


def sharpen(m, amount):
    c = m.colors.astype(float)
    src, dst = m.faces.ravel(), np.roll(m.faces, 1, axis=1).ravel()
    lo, hi = c.copy(), c.copy()
    np.minimum.at(lo, src, c[dst])
    np.maximum.at(hi, src, c[dst])
    avg = (
        np.stack([np.bincount(src, v[dst], minlength=len(c)) for v in c.T], 1)
        / np.maximum(1, np.bincount(src, minlength=len(c)))[:, None]
    )
    return np.clip(c + amount * (c - avg), lo, hi).round().astype("uint8")


root = out.parent / "chroma"
rows = []
for tag in ["spot", "orb", "panel", "stripe", "rib"]:
    path = root / f"{tag}-legacy.glb"
    if not path.exists():
        continue
    m = Mesh.load(path)
    obj = shape(tag)
    variants = [_LINEAR[sharpen(m, a)].astype(float) / 65535 for a in [0, 0.5, 1, 2]]
    Mesh(m.vertices, m.faces, sharpen(m, 1)).save(
        root / "release" / f"{tag}-sharp.glb", unlit=True
    )
    for k in ["front", "back", "left", "right", "top", 37, 65, 125, 155, -135, -45]:
        z, g = obj.render(k, 192)
        flat = np.clip(
            np.asarray(images(obj, tag, [k])[k])[:, :, :3].astype(float)
            * 180
            / np.maximum(1, np.asarray(photo(z, g))[:, :, :3].mean(2, keepdims=True)),
            0,
            255,
        )
        band = (
            maximum_filter(flat[:, :, 0], 5) - minimum_filter(flat[:, :, 0], 5)
        ) > 20
        scores = []
        for c in variants:
            d, x = raster(m.vertices @ rotation(k).T * 96, m.faces, c, 192)
            mask = band & binary_erosion(np.isfinite(d) & np.isfinite(z), iterations=2)
            srgb = np.where(
                x < 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055
            )
            scores.append(abs(np.round(srgb[mask] * 255) - flat[mask]).sum() / 3)
        rows.append([tag, k, mask.sum(), *scores])
    data = np.asarray([r[2:] for r in rows if r[0] == tag]).sum(0)
    print(tag, data[1:] / data[0], flush=True)
with open(root / "release/edge.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(["case", "angle", "pixels", "sum0", "sum0.5", "sum1", "sum2"])
    w.writerows(rows)

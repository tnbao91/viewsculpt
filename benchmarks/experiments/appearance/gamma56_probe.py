"""Estimate transfer from two sides of a cylindrical rim."""

import numpy as np
from depth55 import root
from depth55_cast import images, tags
from PIL import Image


def encode(g, mode):
    x = g / 255.0
    if mode == "srgb":
        x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    else:
        x = x ** (1 / float(mode))
    return np.rint(255 * x).astype("uint8")


def cost(g, m):
    y, x = np.where(m)
    mid = (y.max() + y.min()) // 2
    row = np.median(g[mid - 13 : mid + 13], 0)[x.min() : x.max() + 1]
    flat = np.median(row[10:17])
    lo = min(row[:10].min(), row[-10:].min(), row.min())
    cols = np.stack([row[:10], row[::-1][:10]])
    loss = []
    for gamma in [1.0, 2.2]:
        u = (cols**gamma - lo**gamma) / (flat**gamma - lo**gamma)
        slope = np.sqrt(max(1e-6, u.max() ** 2 - 1))
        a, b = u
        mask = (np.minimum(a, b) > 0.04) & (np.minimum(a, b) < 0.94)
        res = ((a + b) / 2) ** 2 + ((a - b) / (2 * slope)) ** 2 - 1
        loss.append(np.median(res[mask]) if mask.any() else np.nan)
    return loss


if __name__ == "__main__":
    for t, p in [(t, images(t)["front"]) for t in tags] + [
        (i, root / "55223" / f"{i}.png") for i in range(40)
    ]:
        im = np.array(Image.open(p))
        print(
            t,
            *[
                np.round(cost(encode(im[:, :, 0], q), im[:, :, 3] > 0), 3)
                for q in (1, "srgb")
            ],
        )

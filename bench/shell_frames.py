"""Paired views and pixel-aligned elevation profiles for the local viewer."""

import sys

import numpy as np
from basin_audit import release, test
from PIL import Image
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import normals, render, rotation


def build(tag, test=test, release=release):
    objs, data = test(tag)
    size = 320
    page = Image.new("RGB", (size * 3, 19 * size))
    for j, m in enumerate(objs):
        N = normals(m.vertices, m.faces)
        for i in range(19):
            R = Rotation.from_euler("x", 5 * i, degrees=True).as_matrix() @ rotation(0)
            z, G = render(m.vertices * size / 2, m.faces, R, size, N)
            lum = 54 + 197 * np.maximum(0, G @ [-0.53, 0.56, 0.636])
            tile = np.where(
                np.isfinite(z)[:, :, None],
                lum[:, :, None] * [0.94, 0.97, 1],
                [17, 25, 35],
            )
            page.paste(
                Image.fromarray(tile.clip(0, 255).astype("uint8")), (j * size, i * size)
            )
    page.save(release / f"{tag}.webp", lossless=True, method=2)
    np.save(release.parent / f"{tag}.npy", np.stack([d["top"][0] for d in data]))


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        build(tag)

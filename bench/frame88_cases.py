"""Controlled sloped frame pairs for development of version 88."""

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import marching_cubes

from viewsculpt import Mesh
from viewsculpt.mesh import rotation


def emit(name, xyz, faces, slope, light):
    folder = Path("audit/frame88") / name
    folder.mkdir(exist_ok=True)
    center = (xyz.min(0) + xyz.max(0)) / 2
    scale = 1.68 / np.ptp(xyz, axis=0).max()
    m = Mesh((xyz - center) * scale, faces)
    m.save(folder / "truth.glb")
    for k in ("front", "left", "back", "right", "top"):
        z, n = m.render(k, 192)
        y, x = np.indices(z.shape)
        tone = 0.32 + 0.68 * np.clip(n @ light, 0, 1)
        pt = (
            np.stack((x - 95.5, 95.5 - y, np.where(np.isfinite(z), z, 0)), 2)
            @ rotation(k)
            / (96 * scale)
            + center
        )
        seat = (
            (pt[:, :, 2] > -26)
            & (pt[:, :, 1] - slope * pt[:, :, 2] >= -9.1)
            & (pt[:, :, 1] < 16)
        )
        rgb = tone[:, :, None] * np.where(
            seat[:, :, None], [205, 40, 12], [103, 81, 48]
        )
        Image.fromarray(np.dstack((rgb, np.isfinite(z) * 255)).astype("uint8")).save(
            folder / (k + ".png")
        )


x, y, z = np.ogrid[-60:61, -60:61, -50:51]


def box(dx, dy, dz, rx, ry, rz):
    return np.minimum(np.minimum(rx - abs(dx), ry - abs(dy)), rz - abs(dz))


def generate(
    name, slope, solid, back=33, front=43, opening=21, light=(-0.59, 0.53, 0.59)
):
    f = box(x, y - 39, z + 32, 47, 13, 8)
    t = y - z * slope
    f = np.maximum(f, box(x, t - 1, z - 6, 50, 10, 30))
    for sign in [-1, 1]:
        f = np.maximum(f, box(x - sign * back, y + 9, z + 32, 3, 44, 3))
        f = np.maximum(f, box(x - sign * front, y + 29, z - 29, 3, 24, 3))
    extent = back + (z + 32) * (front - back) / 61
    cross = box(x, t + 12, z + 1, extent + 3, 4, 34)
    if not solid:
        cross = np.minimum(cross, -box(x, t + 12, z + 1, extent - 3, 6, opening))
    f = np.maximum(f, cross)
    v, faces, *_ = marching_cubes(
        f, 0, gradient_direction="ascent", allow_degenerate=False
    )
    emit(name, v - [60, 60, 50], faces, slope, light)


if __name__ == "__main__":
    for name, slope, solid in [
        ("Arch", 0.105, False),
        ("Panel", 0.105, True),
        ("Level", 0, True),
        ("Shallow", 0.055, False),
    ]:
        generate(name, slope, solid)

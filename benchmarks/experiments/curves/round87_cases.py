"""Additional shapes held out during version 87 development."""

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import marching_cubes

from viewsculpt import Mesh
from viewsculpt.mesh import rotation


def emit(name, xyz, faces, mode=None):
    folder = Path("audit/round87") / name
    folder.mkdir(exist_ok=True)
    center = (xyz.min(0) + xyz.max(0)) / 2
    scale = 1.68 / np.ptp(xyz, axis=0).max()
    m = Mesh((xyz - center) * scale, faces)
    m.save(folder / "truth.glb")
    for k in ("front", "left", "back", "right", "top"):
        z, n = m.render(k, 192)
        y, x = np.indices(z.shape)
        tone = 0.32 + 0.68 * np.clip(n @ [-0.59, 0.53, 0.59], 0, 1)
        rgb = tone[:, :, None] * [107, 179, 156]
        if mode:
            pt = (
                np.stack((x - 95.5, 95.5 - y, np.where(np.isfinite(z), z, 0)), 2)
                @ rotation(k)
                / (96 * scale)
                + center
            )
            seat = (pt[:, :, 2] > -23) & (pt[:, :, 1] >= -9) & (pt[:, :, 1] <= 13)
            rgb = tone[:, :, None] * np.where(
                (seat & (mode != "Mono"))[:, :, None], [200, 30, 10], [108, 84, 47]
            )
        if mode == "Print" and k == "top":
            rgb[seat & ((x + y) % 20 < 6)] *= 0.4
        Image.fromarray(np.dstack((rgb, np.isfinite(z) * 255)).astype("uint8")).save(
            folder / (k + ".png")
        )


x, y, z = np.ogrid[-60:61, -60:61, -50:51]
for name, e in [("Curve", 3), ("Firm", 6), ("Print", 3)]:

    def rounded(dx, dy, dz, rx, ry, rz):
        return 1 - (abs(dx / rx) ** e + abs(dy / ry) ** e + abs(dz / rz) ** e) ** (
            1 / e
        )

    f = rounded(x, y - 39, z + 32 - 4 * (x / 46) ** 2, 46, 14, 9)
    f = np.maximum(f, rounded(x, y - 1, z - 8, 50, 11, 30))

    def box(dx, dy, dz, rx, ry, rz):
        return np.minimum(np.minimum(rx - abs(dx), ry - abs(dy)), rz - abs(dz))

    for sign in [-1, 1]:
        f = np.maximum(f, box(x - sign * 34, y + 9, z + 32, 3, 44, 3))
        f = np.maximum(f, box(x - sign * 44, y + 32, z - 29, 3, 21, 3))
    f = np.maximum(f, box(x, y + 12, z, 46, 3, 38))
    v, faces, *_ = marching_cubes(
        f, 0, gradient_direction="ascent", allow_degenerate=False
    )
    emit(name, v - [60, 60, 50], faces, name)

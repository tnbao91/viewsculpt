"""Additional shapes held out during version 86 development."""

from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image

from viewsculpt import Mesh
from viewsculpt.mesh import rotation


def emit(name, xyz, faces, mode=None):
    folder = Path("audit/sections86") / name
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
        Image.fromarray(np.dstack((rgb, np.isfinite(z) * 255)).astype("uint8")).save(
            folder / (k + ".png")
        )


for count, angle in [
    (6, 12),
    (8, 21),
    (10, 8),
    (12, 11),
    (7, 23),
    (4, 0),
    (96, 0),
    (5, 32),
    (9, 17),
    (11, 14),
]:
    s = tm.creation.revolve(
        [(0, -60), (22, -60), (38, -40), (32, 10), (16, 22), (15, 62), (0, 62)],
        sections=count,
    )
    s.apply_transform(tm.transformations.rotation_matrix(np.deg2rad(angle), [0, 0, 1]))
    emit("V" + str(count), s.vertices[:, [0, 2, 1]] * [1, 1, -1], s.faces)
for name in ("Stool", "Bridge", "Mono"):
    pieces = []

    def box(d, c):
        pieces.append(tm.creation.box(d).apply_translation(c))

    box([92, 26, 16], [0, 41, -32])
    box([92, 6, 76], [0, -12, 0])
    box([100, 20, 58], [0, 1, 8])
    for sign in (-1, 1):
        box([6, 88, 6], [34 * sign, -9, -32])
        box([6, 42, 6], [44 * sign, -32, 29])
    if name == "Bridge":
        box([68, 6, 6], [0, 0, -32])
    s = tm.boolean.union(pieces, engine="manifold")
    emit(name, s.vertices, s.faces, name)

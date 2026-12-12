"""Synthetic controls for weakly lit relief. Mesh used only for rendering and scoring."""

import sys

import numpy as np
import trimesh
from PIL import Image
from relief_probe import dest, names

from viewsculpt import Mesh
from viewsculpt.mesh import rotation


def build(tag):
    objects = []

    def sphere(center, radius):
        obj = trimesh.creation.icosphere(subdivisions=4)
        obj.vertices = obj.vertices * radius + center
        objects.append(obj)

    sphere([-4, 29, 3], [40, 43, 33])
    sphere([-4, -32, -4], [34, 38, 27])
    for sign in [-1, 1]:
        sphere([-4 + sign * 30, 63, -3], [12, 19, 9])
        sphere([-4 + sign * 32, -24, 2], [9, 20, 10])
        sphere([-4 + sign * 16, -66, 7], [12, 10, 16])
        if tag != "plain":
            sphere([-4 + sign * 14, 35, 34], [5, 6, 4])
    sphere([-4, 19, 34], [14, 10, 8])
    sphere([-4, 23, 41], [6, 4, 3])
    if tag == "badge":
        for k in range(3):
            sphere([-8 + 4 * k, 52, 31], [1.9, 5, 3])
    t = trimesh.util.concatenate(objects)
    return Mesh(t.vertices / 96, t.faces)


if __name__ == "__main__":
    from clay_five import run

    for tag in sys.argv[1:]:
        m = build(tag)
        folder = dest / "fresh" / tag
        folder.mkdir(parents=True, exist_ok=True)
        m.save(folder / "truth.glb")
        for k, gain in zip(names, [0.92, 1, 1.02, 1.06, 0.98]):
            z, p = m.render(k, 192)
            sun = rotation(k) @ np.array([-0.72, 0.58, -0.38])
            gray = (79 + 122 * np.maximum(0, p @ sun) + 22 * p[:, :, 2]) * gain
            rgba = np.dstack(
                [
                    np.clip(gray[:, :, None] * [1, 0.98, 1.02], 0, 255),
                    np.isfinite(z) * 255,
                ]
            )
            Image.fromarray(rgba.astype("uint8")).save(folder / (k + ".png"))
        run(folder, folder / "auto", feet=True, auto_light=True)

"""Analytic manufactured shapes to measure planar ripple."""

from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image

from viewsculpt import Mesh


def emit(name, shape):
    v = shape.vertices
    m = Mesh(
        (v - (v.min(0) + v.max(0)) / 2) * 1.68 / np.ptp(v, axis=0).max(), shape.faces
    )
    out = Path("audit/plane89") / name
    out.mkdir(exist_ok=True)
    m.save(out / "truth.glb")
    for key in ("front", "left", "back", "right", "top"):
        z, n = m.render(key, 192)
        shade = 0.35 + 0.65 * np.clip(n @ [-0.47, 0.65, 0.59], 0, 1)
        Image.fromarray(
            np.dstack(
                [shade[..., None] * [121, 157, 207], np.isfinite(z) * 255]
            ).astype("uint8")
        ).save(out / (key + ".png"))


def tilt(shape, pitch, axis=(1, 0, 0)):
    return shape.apply_transform(
        tm.transformations.rotation_matrix(np.deg2rad(pitch), axis)
    )


def wedge(slope):
    return tm.convex.convex_hull(
        np.array(
            [
                [x, y, z]
                for x in (-58, 58)
                for z in (-50, 50)
                for y in (-27, 13 + z * slope)
            ]
        )
    )


if __name__ == "__main__":
    emit("Ramp", wedge(0.158))
    emit("Tray", tilt(tm.creation.box([110, 15, 87]), -7.3))
    emit(
        "Taper",
        tm.convex.convex_hull(
            np.array(
                [
                    [x * sign, y, z * sgn]
                    for x, y, z in ((52, -64, 35), (36, 64, 27))
                    for sign in [-1, 1]
                    for sgn in [-1, 1]
                ]
            )
        ),
    )
    emit("Fin", tilt(tm.creation.box([19, 110, 66]), 14, (0, 0, 1)))
    emit("Drum", tm.creation.cylinder(radius=48, height=113, sections=100))
    emit(
        "Steps",
        tm.boolean.union(
            [
                tm.creation.box([100, 18, 105 - 22 * i]).apply_translation(
                    [0, 16 * i, -11 * i]
                )
                for i in range(5)
            ],
            engine="manifold",
        ),
    )

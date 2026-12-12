"""Controller shells with rounded and circular buttons, including negative controls."""

import numpy as np
from keys51_run import names, root
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh

cases = {
    "near": (6, 5, "rect"),
    "stack": (10, 5, "rect"),
    "dual": (12, 3, "circle"),
    "knob": (7, 3, "one"),
}


def create(t):
    depth, r, kind = cases[t]
    x, y, z = [a.astype("f") for a in np.ogrid[-70:71, -90:91, -54:55]]

    def box(x, y, z, w, h, d, r):
        return (
            np.sqrt(
                np.maximum(abs(x) - w + r, 0) ** 2
                + np.maximum(abs(y) - h + r, 0) ** 2
                + np.maximum(abs(z) - d + r, 0) ** 2
            )
            - r
        )

    field = box(x, y, z, 49, 78, 19, 10)
    field = np.minimum(field, box(x + 9, y + 56, z - 19, 18, 8, 5, 3))
    if depth:
        field = np.maximum(field, -box(x - 4, y - 16, z - 34 + depth, 29, 42, 15, r))
    layout = (
        [(4, 16, 13, 13)]
        if kind == "one"
        else [(4, 35, 11, 10), (4, -3, 11, 10)]
        if kind == "circle"
        else [(4, 39, 12, 6), (4, 17, 12, 6), (4, -6, 12, 6)]
    )
    for i, (u, v, w, h) in enumerate(layout):
        height = 4 + i % 2
        a = z - (19 - depth + height - 9)
        if kind == "circle":
            button = (
                np.sqrt(
                    np.maximum(np.hypot(x - u, y - v) - w + 3, 0) ** 2
                    + np.maximum(abs(a) - 6, 0) ** 2
                )
                - 3
            )
        else:
            button = box(x - u, y - v, a, w, h, 9, 3 + i % 2)
        field = np.minimum(field, button)
    vertices, faces, *_ = marching_cubes(
        gaussian_filter(-field, 0.72), 0, allow_degenerate=False
    )
    vertices = (vertices - [70, 90, 54]) / 96
    a, b, c = vertices[faces.T]
    if (a * np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1].copy()
    return Mesh(vertices, faces)


if __name__ == "__main__":
    for t in cases:
        m = create(t)
        folder = root / t
        folder.mkdir(exist_ok=True)
        m.save(folder / "target.glb")
        for v in names:
            z, p = m.render(v, 192)
            gray = 70 + 125 * np.maximum(p @ [-0.49, 0.63, 0.6], 0) + 20 * p[:, :, 2]
            rgb = gray[:, :, None] * [1.03, 1, 0.97]
            Image.fromarray(
                np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8")
            ).save(folder / f"{v}.png")
        print(t, flush=True)

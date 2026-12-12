"""Controller shells with rounded and circular buttons, including negative controls."""

import numpy as np
from keys51_run import names, root
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh

cases = {
    "arc": (11, 4, "circle"),
    "bank": (8, 5, "rect"),
    "flush": (0, 4, "rect"),
    "low": (4, 5, "rect"),
    "wide": (14, 6, "rect"),
    "raised": (6, 4, "circle"),
}


def create(t):
    depth, r, kind = cases[t]
    x, y, z = [a.astype("f") for a in np.ogrid[-90:91, -80:81, -54:55]]

    def box(x, y, z, w, h, d, r):
        return (
            np.sqrt(
                np.maximum(abs(x) - w + r, 0) ** 2
                + np.maximum(abs(y) - h + r, 0) ** 2
                + np.maximum(abs(z) - d + r, 0) ** 2
            )
            - r
        )

    field = box(x, y, z, 80, 58, 23, 15)
    field = np.minimum(field, box(x - 61, y + 16, z - 18, 7, 21, 11, 5))
    if depth:
        field = np.maximum(field, -box(x + 11, y - 4, z - 38 + depth, 53, 37, 15, r))
    for i, (u, v, w, h) in enumerate(
        [
            (-42, 15, 10, 12),
            (-9, 15, 10, 10),
            (18, 15, 9, 11),
            (-26, -11, 11, 8),
            (8, -11, 12, 8),
        ]
    ):
        height = (5 + i % 3) if t != "raised" else 9
        a = z - (23 - depth + height - 9)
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
        gaussian_filter(-field, 0.82), 0, allow_degenerate=False
    )
    vertices = (vertices - [90, 80, 54]) / 96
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
            gray = 70 + 125 * np.maximum(p @ [-0.6, 0.47, 0.64], 0) + 20 * p[:, :, 2]
            rgb = gray[:, :, None] * [1.03, 1, 0.97]
            Image.fromarray(
                np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8")
            ).save(folder / f"{v}.png")
        print(t, flush=True)

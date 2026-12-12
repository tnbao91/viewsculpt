"""Post-freeze transfer tests, including independently meshed SDF dividers."""

import numpy as np
from caps52_cases import solid
from caps52_normals import weighted
from PIL import Image
from rib54_run import fresh, names, root
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt.mesh import Mesh, render, rotation


def case(t):
    x, y, z = np.ogrid[-82:83, -77:78, -30:31]
    if t in ["softbar", "softlow", "bevel"]:

        def sdf(x, y, z, r):
            return (
                np.sqrt(
                    np.maximum(x + r, 0) ** 2
                    + np.maximum(y + r, 0) ** 2
                    + np.maximum(z + r, 0) ** 2
                )
                - r
            )

        u = sdf(abs(x) - 70, abs(y) - 60, abs(z) - 19, 9)
        floor = {"softbar": 5, "softlow": 13, "bevel": 3}[t]
        u = np.maximum(
            u,
            -sdf(abs(x - 3) - 48, abs(y + 1) - 39, floor - z, 5 if t == "bevel" else 3),
        )
        u = np.minimum(
            u,
            sdf(
                abs(x - 8) - 5, abs(y + 1) - 30, abs(z - floor) - min(8, 18 - floor), 3
            ),
        )
        v, f, *_ = marching_cubes(-gaussian_filter(u, 0.7), 0, allow_degenerate=False)
        v = (v - [82, 77, 30]) / 96
        a, b, c = v[f.T]
        if (a * np.cross(b, c)).sum() < 0:
            f = f[:, ::-1].copy()
        return Mesh(v, f)
    shell = solid(0, 0, 74, 57, -19, 19, 6, 6, 10)
    floor = {"triple": 4, "rear": 8, "inset": 9}[t]
    shell -= solid(3, -1, 54, 38, floor, 26, 4, 2, 7)
    if t == "triple":
        for x in [-24, 3, 30]:
            shell += solid(x, -1, 4, 31, floor - 4, floor + 7, 2, 2, 3)
    if t == "rear":
        shell += solid(3, -6, 46, 5, floor - 4, floor + 6, 2, 2, 3)
        shell = shell.rotate((0, 180, 0))
    if t == "inset":
        shell += solid(0, 2, 19, 21, floor - 5, floor + 7, 2, 4, 8)
    o = shell.to_mesh()
    return Mesh(
        np.array(o.vert_properties[:, :3], float) / 96, np.array(o.tri_verts, int)
    )


if __name__ == "__main__":
    for t in fresh:
        path = root / t
        path.mkdir(exist_ok=True)
        m = case(t)
        m.save(path / "target.glb")
        for k in names:
            z, n = render(
                m.vertices * 96,
                m.faces,
                rotation(k),
                192,
                weighted(m) if t in ["triple", "rear", "inset"] else None,
            )
            g = 71 + 118 * np.maximum(0, n @ [-0.59, 0.49, 0.64]) + 21 * n[:, :, 2]
            if t == "rear":
                g = gaussian_filter(g, 0.48)
            Image.fromarray(
                np.dstack(
                    [g[:, :, None] * [0.97, 1.02, 1], np.isfinite(z) * 255]
                ).astype("uint8")
            ).save(path / f"{k}.png")

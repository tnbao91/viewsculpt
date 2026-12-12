"""Test recessed dividers at varied locations, depths and orientations."""

import numpy as np
from caps52_cases import solid
from caps52_normals import weighted
from PIL import Image
from rib54_run import archived, extra, names, old_truth, root
from scipy.ndimage import gaussian_filter

from viewsculpt.mesh import Mesh, render, rotation


def generate(t):
    path = root / t
    path.mkdir(exist_ok=True)
    if t.startswith("blur-"):
        u = t[5:]
        old_truth(u).save(path / "target.glb")
        for k, f in archived(u).items():
            x = np.array(Image.open(f))
            x[:, :, :3] = (
                gaussian_filter(x[:, :, :3].astype(float), (0.65, 0.65, 0))
                .round()
                .astype("uint8")
            )
            Image.fromarray(x).save(path / f"{k}.png")
        return
    shell = solid(0, 0, 71, 60, -18, 18, 6, 6, 11)
    depth = {"split": 13, "cross": 12, "pair": 15, "stub": 7, "flank": 14, "haze": 14}[
        t
    ]
    floor = 18 - depth
    shell -= solid(-3, 2, 50, 39, floor, 28, 4, 2, 7)
    pieces = {
        "split": [(7, 2, 5, 33, 8)],
        "cross": [(-3, -3, 43, 5, 6)],
        "pair": [(-20, 2, 4, 32, 9), (14, 2, 4, 32, 9)],
        "stub": [(1, 2, 6, 29, 4)],
        "flank": [(-13, 2, 5, 32, 8)],
        "haze": [(8, 2, 4, 33, 7)],
    }[t]
    for x, y, w, h, d in pieces:
        shell += solid(x, y, w, h, floor - 4, floor + d, 1, 2, 3)
    if t == "flank":
        shell = shell.rotate((0, -90, 0))
    o = shell.to_mesh()
    m = Mesh(np.array(o.vert_properties[:, :3], float) / 96, np.array(o.tri_verts, int))
    m.save(path / "target.glb")
    for k in names:
        z, n = render(
            m.vertices * 96,
            m.faces,
            rotation(k),
            192,
            None if t in ["flank", "stub"] else weighted(m),
        )
        g = 68 + 122 * np.maximum(0, n @ [-0.53, 0.56, 0.63]) + 20 * n[:, :, 2]
        if t == "haze":
            g = gaussian_filter(g, 0.8)
        Image.fromarray(
            np.dstack([g[:, :, None] * [1, 0.98, 1.02], np.isfinite(z) * 255]).astype(
                "uint8"
            )
        ).save(path / f"{k}.png")


if __name__ == "__main__":
    for t in extra:
        generate(t)

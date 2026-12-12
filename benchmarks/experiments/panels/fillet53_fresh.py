"""Unseen designs generated after freezing the audit wheel."""

import numpy as np
from caps52_cases import solid
from caps52_normals import weighted
from fillet53_run import extra, names, root
from PIL import Image

from viewsculpt.mesh import Mesh, render, rotation

for t in extra[-4:]:
    folder = root / t
    folder.mkdir(exist_ok=True)
    shell = solid(0, 0, 62, 69, -18, 18, 6, 6, 11)
    depth, r = {"dock": (12, 5), "plate": (6, 3), "side": (10, 4), "locker": (14, 4)}[t]
    floor = 18 - depth
    shell -= solid(-4, 9, 40, 39, floor, 30, r, 2, 8)
    if t == "dock":
        for y in [-5, 22]:
            shell += solid(-4, y, 27, 7, floor - 5, floor + 7, 2, 3, 5)
    if t == "locker":
        shell += solid(-4, 9, 8, 21, floor - 5, floor + 9, 2, 4, 6)
    if t == "side":
        shell += solid(8, 13, 11, 18, floor - 6, floor + 5, 2, 3, 5)
        shell += solid(-20, 5, 8, 11, floor - 6, floor + 6, 2, 3, 5)
        shell = shell.rotate((0, 90, 0))
    obj = shell.to_mesh()
    m = Mesh(
        np.array(obj.vert_properties[:, :3], float) / 96, np.array(obj.tri_verts, int)
    )
    m.save(folder / "target.glb")
    for k in names:
        z, n = render(
            m.vertices * 96,
            m.faces,
            rotation(k),
            192,
            weighted(m) if t in ["plate", "locker"] else None,
        )
        g = 69 + 118 * np.maximum(0, n @ [-0.56, 0.52, 0.65]) + 20 * n[:, :, 2]
        Image.fromarray(
            np.dstack([g[:, :, None] * [1, 0.98, 1.02], np.isfinite(z) * 255]).astype(
                "uint8"
            )
        ).save(folder / f"{k}.png")

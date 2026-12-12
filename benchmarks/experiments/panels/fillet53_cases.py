"""Plain containers, a ribbed bin, a through cut and negative controls."""

import shutil

import numpy as np
from caps52_cases import solid
from caps52_normals import weighted
from fillet53_run import extra, names, previous, root
from PIL import Image

from viewsculpt.mesh import Mesh, render, rotation

for t in extra[:-4]:
    folder = root / t
    folder.mkdir(exist_ok=True)
    if t.startswith("angle"):
        shutil.copytree(previous.parent / t, folder, dirs_exist_ok=True)
        shutil.copyfile(previous.parent / t[6:] / "target.glb", folder / "target.glb")
        continue
    shell = solid(0, 0, 68, 56, -16, 16, 6, 5, 10)
    depth = {"tray": 9, "bin": 16, "frame": 40, "tile": 0, "channel": 8, "shallow": 5}[
        t
    ]
    if depth:
        shell -= solid(3, -3, 48, 37 if t != "channel" else 65, 16 - depth, 30, 4, 2, 7)
    if t == "tile":
        shell += solid(3, -3, 48, 37, 5, 22, 4, 4, 7)
    if t == "bin":
        shell += solid(3, -3, 4, 32, -6, 8, 2, 2, 3)
    obj = shell.to_mesh()
    m = Mesh(
        np.array(obj.vert_properties[:, :3], float) / 96, np.array(obj.tri_verts, int)
    )
    m.save(folder / "target.glb")
    for k in names:
        z, n = render(m.vertices * 96, m.faces, rotation(k), 192, weighted(m))
        g = 66 + 129 * np.maximum(0, n @ [-0.49, 0.59, 0.64]) + 17 * n[:, :, 2]
        Image.fromarray(
            np.dstack([g[:, :, None] * [1.02, 1, 0.98], np.isfinite(z) * 255]).astype(
                "uint8"
            )
        ).save(folder / f"{k}.png")

import sys
from pathlib import Path

import material71_cases as c
import numpy as np
import trimesh
from PIL import Image

from viewsculpt import Mesh
from viewsculpt.mesh import rotation

root = Path("audit/sweep79")
turns = {"West": -90, "Back": 180, "Tilt": -15, "Slant": 26}
shapes = {
    "Bench": (112, 20, 36, 0, 0),
    "Narrow": (128, 13, 44, -8, 0),
    "Tilted": (114, 25, 40, 12, 14),
    "Wide": (140, 30, 38, 0, 90),
    "Sign": (104, 14, 58, 0, 180),
    "Screen": (120, 18, 48, -12, -18),
}


def shape(t):
    width, depth, height, pitch, yaw = shapes[t]

    def box(dims, loc, r=0, p=0):
        obj = trimesh.creation.box(np.array(dims) - 2 * r)
        if r:
            sphere = trimesh.creation.icosphere(radius=r, subdivisions=2)
            obj = trimesh.convex.convex_hull(
                (obj.vertices[:, None, :] + sphere.vertices).reshape(-1, 3)
            )
        obj.apply_transform(
            trimesh.transformations.rotation_matrix(np.deg2rad(p), [1, 0, 0])
        )
        return obj.apply_translation(loc)

    pieces = [
        box([width, height, depth], [0, 50, -37], min(depth * 0.39, 9), pitch),
        box([width + 8, 18, 110], [0, -10, 0], 6),
    ]
    for x in [-0.33 * width, 0.33 * width]:
        pieces.append(box([6, 111, 6], [x, -10, -37]))
        if t != "Sign":
            pieces.append(box([6, 60, 6], [x, -36, 36]))
    a = trimesh.boolean.union(pieces, engine="manifold")
    v = a.vertices @ rotation(yaw).T
    v = (v - (v.min(0) + v.max(0)) / 2) * 1.68 / np.ptp(v, axis=0).max()
    m = Mesh(v, a.faces)
    dst = root / t
    dst.mkdir(exist_ok=True)
    m.save(dst / "truth.glb")
    for k in c.names:
        z, n = m.render(k, 192)
        rgb = (0.28 + 0.72 * np.maximum(n @ [-0.44, 0.65, 0.62], 0))[..., None] * [
            140,
            184,
            225,
        ]
        Image.fromarray(
            np.dstack([rgb, 255 * np.isfinite(z)]).clip(0, 255).astype("uint8")
        ).save(dst / (k + ".png"))


tags = [t + "-base" for t in turns] + list(shapes)
if __name__ == "__main__":
    if sys.argv[1] == "build":
        for t, angle in turns.items():
            c.render("SheenChair", folder=root, label=t, angle=angle)
        for t in shapes:
            shape(t)
        c.root = root
        c.cache(tags)
    else:
        c.root = root
        c.edge49_batch.install()
        print(c.viewsculpt.__file__)
        for t in tags:
            print(t, flush=True)
            res = c.viewsculpt.reconstruct(c.images(t), aligned=True, size=192)
            res.save(root / t / (sys.argv[1] + ".glb"))
            print(res.report.get("links"), flush=True)

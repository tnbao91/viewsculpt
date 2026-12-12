"""Revolved profiles with a painted waist, a cavity and smooth or squared walls."""

import runpy
import sys
from pathlib import Path

import edge49_case
import numpy as np
import trimesh
from general57 import names
from PIL import Image

import viewsculpt
from viewsculpt import Mesh

root = Path("audit/radial66")
profiles = {
    "paint": [
        (0, -76),
        (32, -76),
        (32, -47),
        (29, -46),
        (29, 14),
        (32, 15),
        (32, 50),
        (17, 64),
        (17, 76),
        (0, 76),
    ],
    "cup": [(0, -74), (23, -74), (33, 74), (29, 74), (19, -68), (0, -68)],
    "decanter": [
        (0, -72),
        (25, -72),
        (32, -63),
        (36, -39),
        (34, -21),
        (19, 14),
        (11, 23),
        (11, 65),
        (15, 65),
        (15, 72),
        (0, 72),
    ],
    "corners": [
        (0, -78),
        (34, -78),
        (34, -56),
        (29, -53),
        (29, 39),
        (34, 42),
        (34, 64),
        (10, 78),
        (0, 78),
    ],
}


def images(t):
    return {k: root / t / (k + ".png") for k in names}


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for t, path in profiles.items():
            d = root / t
            d.mkdir(exist_ok=True)
            obj = trimesh.creation.revolve(np.array(path), sections=128)
            x, y, z = obj.vertices.T
            if t == "corners":
                a = np.hypot(x, y) / np.maximum((x**6 + y**6) ** (1 / 6), 1)
                a = np.where((z > -55) & (z < 42), a, 1)
                x, y = x * a, y * a
            m = Mesh(np.c_[x, z, -y] / 96, obj.faces)
            m.save(d / "truth.glb")
            for k, p in images(t).items():
                depth, n = m.render(k, 192)
                g = 64 + 165 * np.clip(n @ [0.61, 0.32, 0.71], 0, 1)
                rgb = g[:, :, None] * np.array([1, 0.9, 0.8])
                if t == "paint" and k != "top":
                    rgb[:, 83:109] *= [0.08, 0.32, 0.81]
                Image.fromarray(
                    np.dstack([rgb, 255 * np.isfinite(depth)]).astype("uint8")
                ).save(p)
        edge49_case.images = images
        sys.argv[1:] = profiles.keys()
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        import edge49_batch
        import general57_score as score

        edge49_batch.install()
        score.root = root
        print(viewsculpt.__file__, flush=True)
        mode = sys.argv[1]
        for t in profiles:
            r = viewsculpt.reconstruct(images(t), aligned=True, size=192)
            print(t, r.report["multiview"].get("radial"), flush=True)
            r.save(root / t / (mode + ".glb"))
            score.audit(t, mode)

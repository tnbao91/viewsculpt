"""Vary opening, depth, tessellation, illumination and shading independently."""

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
from viewsculpt.clay_math import fragments
from viewsculpt.mesh import rotation

root = Path("audit/vessel67")
# height, base radius, upper radius, thickness, recess, sections, light
cases = {
    "tall": (144, 21, 35, 3, 139, 96, (-0.42, 0.48, 0.75)),
    "heavy": (144, 21, 35, 3, 92, 96, (-0.42, 0.48, 0.75)),
    "shallow": (144, 21, 35, 3, 18, 96, (-0.42, 0.48, 0.75)),
    "closed": (144, 21, 35, 3, 0, 96, (-0.42, 0.48, 0.75)),
    "wide": (126, 25, 41, 7, 115, 80, (0.23, -0.61, 0.74)),
    "dim": (154, 24, 32, 5, 128, 64, (0.52, 0.66, 0.38)),
    "vertical": (136, 36, 36, 6, 126, 96, (0.32, 0.68, 0.62)),
    "flat-deep": (136, 36, 36, 6, 126, 96, (0.32, 0.68, 0.62)),
    "flat-short": (136, 36, 36, 6, 16, 96, (0.32, 0.68, 0.62)),
}


def images(t):
    return {k: root / t / (k + ".png") for k in names}


def build(t, params):
    h, b, u, w, d, s, light = params
    a = h / 2
    path = [(0, -a), (b, -a), (u, a)]
    if d:
        path.extend(
            [(u - w, a), (u - w - (u - b) * d / h + (4 if t == "steep" else 0), a - d)]
        )
    path.append((0, a - d))
    if t.endswith("-rings"):
        # Subdivide straight walls without changing their shape.
        for i in [3, 1]:
            path.insert(i + 1, tuple(np.mean(path[i : i + 2], axis=0)))
    obj = trimesh.creation.revolve(np.array(path), sections=s)
    x, y, z = obj.vertices.T
    m = Mesh(np.c_[x, z, -y] / 96, obj.faces)
    p = root / t
    p.mkdir(exist_ok=True)
    m.save(p / "truth.glb")
    m = Mesh.load(p / "truth.glb")
    for k, out in images(t).items():
        depth, n = m.render(k, 192)
        if t.startswith("flat"):
            v = m.vertices @ rotation(k).T * 96
            ids = fragments(v, m.faces, 192)[0]
            n = trimesh.Trimesh(v, m.faces, process=False).face_normals[ids]
        gain = 48 + (86 if t == "dim" else 174) * np.clip(n @ light, 0, 1)
        rgb = gain[:, :, None] * [0.85, 0.93, 1.0]
        rgb[~np.isfinite(depth)] = 0
        Image.fromarray(
            np.dstack([rgb, 255 * np.isfinite(depth)]).astype("uint8")
        ).save(out)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for t, p in cases.items():
            build(t, p)
        for k, p in images("flat-short").items():
            assert p.read_bytes() == images("flat-deep")[k].read_bytes(), k
        edge49_case.images = images
        sys.argv[1:] = cases.keys()
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        import json

        import edge49_batch
        import general57_score as score

        edge49_batch.install()
        score.root = root
        print(viewsculpt.__file__, flush=True)
        mode = sys.argv[1]
        for t in sys.argv[2:] or list(cases) + ["cup"]:
            r = viewsculpt.reconstruct(images(t), aligned=True, size=192)
            print(t, r.report["multiview"].get("radial"), flush=True)
            r.save(root / t / (mode + ".glb"))
            (root / t / (mode + ".json")).write_text(
                json.dumps(r.report, default=str, indent=2)
            )
            score.audit(t, mode)

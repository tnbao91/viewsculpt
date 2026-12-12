"""Fixed cameras, identical geometry and illumination, paired base color treatment."""

import runpy
import sys

import edge49_case
import general57_score as score
import numpy as np
import trimesh
from general57 import Mesh, edge49_batch, names
from light64_cases import root
from PIL import Image
from scipy.ndimage import map_coordinates

import viewsculpt
from viewsculpt.clay_math import fragments
from viewsculpt.mesh import rotation

dst = root / "materials"
objects = ["Avocado", "WaterBottle"]
tags = [k + "-" + style for k in objects for style in ["plain", "base"]]


def images(t):
    return {k: dst / t / (k + ".png") for k in names}


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for k in objects:
            obj = trimesh.load(dst / (k + ".glb"), force="mesh", process=False)
            uv = obj.visual.uv.copy()
            texture = np.asarray(obj.visual.material.baseColorTexture.convert("RGB"))
            v = obj.vertices
            v = (v - (v.min(0) + v.max(0)) / 2) * 1.68 / np.ptp(v, axis=0).max()
            m = Mesh(v, obj.faces)
            for style in ["plain", "base"]:
                t = k + "-" + style
                p = dst / t
                p.mkdir(exist_ok=True)
                m.save(p / "truth.glb")
                for name, path in images(t).items():
                    z, n = m.render(name, 192)
                    ids, bary, depth = fragments(
                        v @ rotation(name).T * 96, m.faces, 192
                    )
                    assert np.array_equal(np.isfinite(z), ids >= 0)
                    point = (uv[m.faces[ids]] * bary[:, :, :, None]).sum(2)
                    coords = [
                        (1 - point[:, :, 1]) * (texture.shape[0] - 1),
                        point[:, :, 0] * (texture.shape[1] - 1),
                    ]
                    base = np.stack(
                        [
                            map_coordinates(ch, coords, order=1, mode="nearest")
                            for ch in texture.transpose(2, 0, 1)
                        ],
                        2,
                    )
                    if style == "plain":
                        base = np.full(base.shape, 202)
                    gain = (
                        0.32
                        + 0.64 * np.clip(n @ [-0.53, 0.54, 0.65], 0, 1)
                        + 0.04 * n[:, :, 2]
                    )
                    Image.fromarray(
                        np.dstack(
                            [base * gain[:, :, None], 255 * np.isfinite(z)]
                        ).astype("uint8")
                    ).save(path)
        edge49_case.images = images
        sys.argv[1:] = tags
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        print(viewsculpt.__file__, flush=True)
        score.root = dst
        edge49_batch.install()
        for t in tags:
            r = viewsculpt.reconstruct(images(t), aligned=True, size=192)
            r.save(dst / t / "final.glb")
            score.audit(t, "final")

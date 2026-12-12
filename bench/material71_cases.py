"""Five fixed cameras on Khronos assets, paired Lambertian treatments."""

import runpy
import sys
import time
from pathlib import Path

import edge49_case
import general57_score as score
import numpy as np
import trimesh
from general57 import Mesh, edge49_batch, names
from PIL import Image
from scipy.ndimage import map_coordinates

import viewsculpt
from viewsculpt.clay_math import fragments
from viewsculpt.mesh import rotation

root = Path("audit/material71")
objects = ["Avocado", "BarramundiFish", "Corset", "Lantern", "BoomBox"]
tags = [k + "-" + s for k in objects for s in ["base", "plain"]]


def images(t):
    return {name: root / t / (name + ".png") for name in names}


def render(k, folder=root, angle=0, label=None, light=(-0.53, 0.54, 0.65)):
    path = root / (k + ".glb")
    if not path.exists():
        path = root / k / (k + ".gltf")
    parts = trimesh.load(path, process=False).dump()
    v = (
        np.concatenate([m.vertices for m in parts])
        @ rotation(angle + (90 if k == "BarramundiFish" else 0)).T
    )
    v = (v - (v.min(0) + v.max(0)) / 2) * 1.68 / np.ptp(v, axis=0).max()
    uv = np.concatenate([m.visual.uv for m in parts])
    f = np.vstack(
        [
            m.faces + offset
            for m, offset in zip(
                parts, np.cumsum([0] + [len(m.vertices) for m in parts])
            )
        ]
    )
    labels = np.repeat(np.arange(len(parts)), [len(m.faces) for m in parts])
    mesh = Mesh(v, f)
    for style in ["base", "plain"]:
        p = folder / ((label or k) + "-" + style)
        p.mkdir(parents=True, exist_ok=True)
        mesh.save(p / "truth.glb")
    for name in names:
        z, n = mesh.render(name, 192)
        ids, bary, _ = fragments(v @ rotation(name).T * 96, f, 192)
        assert np.array_equal(np.isfinite(z), ids >= 0)
        rgb = np.zeros((*ids.shape, 3))
        for i, part in enumerate(parts):
            mask = (ids >= 0) & (labels[ids] == i)
            q = (uv[f[ids[mask]]] * bary[mask, :, None]).sum(1)
            mat = part.visual.material
            factor = mat.baseColorFactor
            gain = 1 if factor is None else (np.asarray(factor[:3]) / 255) ** (1 / 2.2)
            if mat.baseColorTexture is None:
                rgb[mask] = 255 * gain
                continue
            if (q < 0).any() or (q > 1).any():
                q %= 1
            tex = np.asarray(mat.baseColorTexture.convert("RGB"))
            pos = [(1 - q[:, 1]) * (len(tex) - 1), q[:, 0] * (tex.shape[1] - 1)]
            rgb[mask] = gain * np.stack(
                [
                    map_coordinates(c, pos, order=1, mode="nearest")
                    for c in tex.transpose(2, 0, 1)
                ],
                1,
            )
        g = 0.32 + 0.64 * np.clip(n @ light, 0, 1) + 0.04 * n[:, :, 2]
        for style, base in [("base", rgb), ("plain", np.full_like(rgb, 202))]:
            Image.fromarray(
                np.dstack([base * g[:, :, None], 255 * np.isfinite(z)])
                .clip(0, 255)
                .astype("uint8")
            ).save(folder / ((label or k) + "-" + style) / (name + ".png"))


def cache(group):
    edge49_case.images = images
    sys.argv[1:] = group
    runpy.run_module("edge49_batch", run_name="__main__")


def run(mode, group, **kwargs):
    score.root = root
    edge49_batch.install()
    print(viewsculpt.__file__, flush=True)
    for t in group:
        for v in viewsculpt.prepare(images(t), 192, aligned=True):
            rgb = v.rgb.copy()
            rgb[~v.mask] = 230
            end = time.time() + 450
            while not edge49_batch.key(rgb).exists():
                if time.time() > end:
                    raise TimeoutError(t)
                time.sleep(1)
        try:
            r = viewsculpt.reconstruct(images(t), aligned=True, size=192, **kwargs)
            r.save(root / t / (mode + ".glb"))
            print(t, r.report["multiview"]["selected"], flush=True)
            score.audit(t, mode)
        except ValueError as e:
            print(t, e, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        for k in objects[1:]:
            render(k)
        cache(tags[2:])
    else:
        run(sys.argv[1], sys.argv[2:] or tags)

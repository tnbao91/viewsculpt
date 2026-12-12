"""Five-view cast-shadow input, one illumination per model."""

import runpy
import sys

import numpy as np
from depth55 import cases, names, root
from PIL import Image
from scipy.ndimage import gaussian_filter

import viewsculpt
from viewsculpt import Mesh
from viewsculpt.mesh import render, rotation

folder = root / "cast"
tags = [f"{t}-{gap}" for t in cases for gap in (2, 10)]


def images(t):
    return {k: folder / t / f"{k}.png" for k in names}


def rgba(m, view, az, el, blur, normals=None):
    z, n = render(m.vertices * 96, m.faces, rotation(view), 192, normals)
    mask = np.isfinite(z)
    y, x = np.where(mask)
    pos = np.stack([x - 95.5, 95.5 - y, z[y, x]], axis=1)
    u, v = np.deg2rad([az, el])
    direction = np.array([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)])
    side = np.array([-np.sin(u), np.cos(u), 0.0])
    cam = np.stack([side, np.cross(direction, side), direction])
    scale = 4
    light, _ = render(
        m.vertices * 96 * scale, m.faces, cam @ rotation(view), 192 * scale
    )
    proj = pos @ cam.T * scale
    col = np.rint(proj[:, 0] + 383.5).astype(int)
    row = np.rint(383.5 - proj[:, 1]).astype(int)
    blocked = light[row, col] - proj[:, 2] > scale * 0.65
    g = np.full_like(z, 230.0)
    g[y, x] = 55 + 171 * (~blocked) * np.clip(n[y, x] @ direction, 0, 1)
    g = gaussian_filter(g, blur)
    return np.dstack([g, g, g, mask * 255]).astype("uint8")


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "build":
        for i, t in enumerate(cases):
            for gap in (2, 10):
                m = Mesh.load(root / t / f"gap{gap}.glb")
                tag = f"{t}-{gap}"
                (folder / tag).mkdir(parents=True, exist_ok=True)
                for k, p in images(tag).items():
                    Image.fromarray(
                        rgba(
                            m,
                            k,
                            [155, 25, 149, 162, 33, 151][i],
                            [42, 39, 44, 40, 37, 46][i],
                            cases[t][5],
                        )
                    ).save(p)
    elif mode == "cache":
        import edge49_case

        edge49_case.images = images
        sys.argv.extend(tags)
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        import edge49_batch

        edge49_batch.install()
        for tag in tags[int(mode) :: 3]:
            print(tag, flush=True)
            result = viewsculpt.reconstruct(
                images(tag), size=192, aligned=True, fusion="clay"
            )
            result.save(folder / tag / "base.glb")

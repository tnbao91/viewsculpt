"""Known solids and open arcs with matched pose, brightness, and material controls."""

import sys

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tube_cases import Mesh
from tube_cases import root as old
from tube_holdout import names, shape

import viewsculpt
from viewsculpt.images import ROT

root = old.parent / "slit"
dest = root / "release"


def scene(kind, angle, aa=True):
    base = shape("slit" if kind == "gap" else "ring")
    rot = Rotation.from_euler("y", angle, degrees=True)
    obj = Mesh(rot.apply(base.vertices), base.faces)
    orientation = (
        rot * Rotation.from_euler("xyz", [-39, 21, 53], degrees=True)
    ).as_matrix()
    data = {}
    n = 384 if aa else 192
    y, x = np.indices((n, n)) - (n - 1) / 2
    for k in names:
        z, p = obj.render(k, n)
        on = np.isfinite(z)
        coords = (np.stack([x, -y, np.where(on, z, 0)], -1) @ ROT[k] @ orientation) * (
            2 / n
        )
        strip = (coords[..., 0] > 0.3) & (abs(coords[..., 1]) < 0.018)
        c = 65 + 136 * np.maximum(0, p @ np.array([0.46, 0.53, 0.71])) + 13 * p[..., 2]
        rgb = np.stack([c, c, c], -1)
        if kind == "contrast":
            rgb[strip & (coords[..., 1] > 0)] = 215
            rgb[strip & (coords[..., 1] <= 0)] = 48
        elif kind == "grey":
            rgb[strip] = 133
        elif kind == "paint":
            rgb[strip] *= 0.42
        elif kind == "white":
            rgb[strip] = 210
        elif kind == "red":
            rgb[strip] *= [1, 0.25, 0.25]
        elif kind == "shadow":
            rgb *= np.where(
                coords[..., 0] > 0.3,
                1 - 0.67 * np.exp(-0.5 * (coords[..., 1] / 0.022) ** 2),
                1,
            )[..., None]
        elif kind == "ink":
            rgb[strip] = 70
        data[k] = np.asarray(
            Image.fromarray(np.dstack([rgb, on * 255]).astype("uint8")).resize(
                (192, 192), Image.Resampling.BOX
            )
        )
    return obj, data


def cache(kind, angle):
    import viewsculpt.sweep as s

    obj, images = scene(kind, angle)
    vs = viewsculpt.prepare(images, 192, aligned=True)
    np.savez_compressed(root / "probe" / f"{kind}-{angle}.npz", **images)
    old = s.residuals
    s.residuals = lambda *a: []
    try:
        m, info = s.fit(vs)
        m.save(root / "probe" / f"{kind}-{angle}.glb")
        print(kind, angle, info["scores"], flush=True)
    except ValueError as exc:
        print(kind, angle, exc, flush=True)
    finally:
        s.residuals = old


if __name__ == "__main__":
    for angle in map(int, sys.argv[1:]):
        for kind in ["gap", "paint", "shadow", "red", "white", "ink", "plain"]:
            cache(kind, angle)

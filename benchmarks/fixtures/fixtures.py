"""Procedural evaluation solids, independent of reconstruction code."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt.mesh import Mesh

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/results"
N = 192


def solid(tag):
    p = np.linspace(-1, 1, 249, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]
    if tag == "seal":
        r = np.sqrt(x * x + y * y)
        shell = np.maximum(r - 0.81, np.abs(z) - 0.255)
        pocket = 0.23 / (1 + np.exp(np.clip((r - 0.38) * 60, -50, 50)))
        grooves = 0.043 * np.exp(-(((r - 0.56) / 0.024) ** 2)) + 0.036 * np.exp(
            -(((r - 0.67) / 0.019) ** 2)
        )
        studs = sum(
            0.054
            * np.exp(
                -((x - 0.47 * np.cos(a)) ** 2 + (y - 0.47 * np.sin(a)) ** 2) / 0.0014
            )
            for a in np.linspace(0, 2 * np.pi, 11, endpoint=False)
        )
        field = np.maximum(shell - 0.075, z - 0.246 + pocket + grooves - studs)
        field = np.maximum(field, -z - 0.22)
    elif tag == "loop":
        r = np.sqrt((x / 1.12) ** 2 + (y / 0.92) ** 2)
        field = np.sqrt((r - 0.51) ** 2 + z * z) - (
            0.216 + 0.021 * np.cos(16 * np.arctan2(y, x))
        )
    elif tag == "otter":
        import trimesh

        obj = trimesh.load(
            ROOT / "examples/assets" / "single-view/sculpt.glb",
            force="mesh",
            process=False,
        )
        v = np.array(obj.vertices)
        v = (v - (v.max(0) + v.min(0)) / 2) * 1.73 / np.ptp(v, axis=0).max()
        return Mesh(v, np.asarray(obj.faces))
    else:
        raise ValueError(tag)
    v, f, _, _ = marching_cubes(gaussian_filter(field, 1.25), 0)
    v = v / 124 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    return Mesh(v, f.copy())


def photo(z, p):
    lambert = np.maximum(0, p @ np.array([-0.51, 0.57, 0.64]))
    value = 88 + 114 * lambert + 18 * p[:, :, 2]
    rgb = np.clip(value[:, :, None] * [0.98, 1, 1.03], 0, 255)
    return Image.fromarray(np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8"))


def generate(tag):
    gt = solid(tag)
    folder = OUT / tag
    folder.mkdir(parents=True, exist_ok=True)
    gt.save(folder / "truth.glb")
    for a in ("front", "left", "right", "back", "top", 37):
        z, p = gt.render(a, N)
        photo(z, p).save(folder / f"{a}.png")


if __name__ == "__main__":
    for tag in ("seal", "loop", "otter"):
        generate(tag)

"""New subjects generated after the adaptive wheel was built."""

import runpy
import sys

import numpy as np
from general57 import Mesh, edge49_batch, images, reconstruct, root
from general57_score import audit
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt

fresh = ["chair", "flask", "sprout", "gear", "knot", "lamp"]


def create(t):
    x, y, z = np.ogrid[-91:92, -91:92, -91:92]

    def rounded(x, y, z, w, h, d, r):
        u, v, s = (
            np.maximum(abs(x) - w + r, 0),
            np.maximum(abs(y) - h + r, 0),
            np.maximum(abs(z) - d + r, 0),
        )
        return np.sqrt(u * u + v * v + s * s) - r

    def blob(x, y, z, a, b, c):
        return (np.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2) - 1) * min(a, b, c)

    def union(*fields):
        return np.minimum.reduce(np.broadcast_arrays(*fields))

    if t == "chair":
        f = rounded(x, y + 7, z, 55, 7, 47, 5)
        for u in [-1, 1]:
            for v in [-1, 1]:
                f = union(
                    f,
                    rounded(x - u * (41 - y * 0.085), y + 41, z - v * 36, 6, 35, 6, 4),
                )
            f = union(f, rounded(x - u * 43, y - 32, z + 37 + y * 0.12, 6, 42, 6, 5))
        f = union(f, rounded(x, y - 58, z + 37 + y * 0.12, 49, 15, 7, 6))
    elif t == "flask":
        r = np.hypot(x, z)
        f = union(
            blob(x, y + 23, z, 53, 53, 53),
            np.maximum(r - 19, abs(y - 37) - 36),
            np.maximum(r - 24, abs(y - 68) - 8),
        )
        f = np.maximum(f, -y - 68)
    elif t == "sprout":
        f = union(
            blob(x, y + 42, z, 42, 34, 34),
            np.maximum(np.hypot(x - 8 * np.sin(y / 14), z) - 6, abs(y - 16) - 36),
            blob(x - 29, y - 33 - x * 0.53, z + 3, 35, 12, 16),
            blob(x + 28, y - 19 + x * 0.57, z - 4, 29, 14, 21),
        )
    elif t == "gear":
        r = np.hypot(x, y)
        f = np.maximum(
            r - 68 - 7 * np.tanh(3 * np.cos(12 * np.arctan2(y, x))), abs(z) - 14
        )
        f = union(f, np.maximum(r - 26, abs(z) - 25))
        f = np.maximum(f, 14 - r)
        for a in np.arange(6) * np.pi / 3:
            f = np.maximum(f, 10 - np.hypot(x - 44 * np.cos(a), y - 44 * np.sin(a)))
    elif t == "knot":
        f = union(
            np.hypot(np.hypot(x + 26, y) - 37, z) - 11,
            np.hypot(np.hypot(x - 26, z) - 37, y) - 11,
        )
        f = union(f, blob(x, y, z, 16, 10, 10))
    else:
        f = union(
            np.maximum(np.hypot(x, z) - 50, abs(y + 66) - 7),
            np.maximum(np.hypot(x + 0.18 * y, z) - 7, abs(y + 13) - 52),
            np.maximum(np.hypot(x + 8, z) - 43 + 0.57 * (y - 44), abs(y - 44) - 29),
        )
    v, faces, *_ = marching_cubes(-gaussian_filter(f, 0.95), 0, allow_degenerate=False)
    v = (v - 91) / 96
    a, b, c = v[faces.T]
    if np.sum(a * np.cross(b, c)) < 0:
        faces = faces[:, ::-1].copy()
    return Mesh(v, faces)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    print(viewsculpt.__file__, flush=True)
    if mode == "build":
        for t in fresh:
            (root / t).mkdir(exist_ok=True)
            m = create(t)
            m.save(root / t / "truth.glb")
            for k, p in images(t).items():
                z, n = m.render(k, 192)
                g = 58 + 143 * np.clip(n @ [0.56, 0.43, 0.71], 0, 1) + 24 * n[:, :, 2]
                Image.fromarray(
                    np.dstack(
                        [g[:, :, None] * [0.92, 1, 1.07], 255 * np.isfinite(z)]
                    ).astype("uint8")
                ).save(p)
    elif mode == "cache":
        import edge49_case

        edge49_case.images = images
        sys.argv.extend(fresh)
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        edge49_batch.install()
        for t in fresh[int(mode) :: 3]:
            for name in ["classic", "adaptive"]:
                r = reconstruct(
                    images(t),
                    aligned=True,
                    size=192,
                    fusion="standard" if name == "adaptive" else "classic",
                )
                label = "standard" if name == "classic" else name
                r.save(root / t / f"{label}.glb")
                audit(t, label)

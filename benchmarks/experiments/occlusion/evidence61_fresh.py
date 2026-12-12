"""Independent poses chosen after freezing .60. Keep these outside development scores."""

import runpy
import sys

import edge49_case
import numpy as np
from evidence61_cases import root as out
from general57 import Mesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
from trace59_blind import edge49_batch, names, reconstruct, score
from trace59_blind import make as old

import viewsculpt

cases = {
    "horse-up": (-33, -8),
    "tripod": (16, 11),
    "stool": (-49, 8),
    "stand": (-24, 7),
    "desk": (43, -8),
    "pouf": (29, 14),
}


def make(t):
    if t not in ("stand", "desk", "pouf"):
        return old(t)
    x, y, z = np.ogrid[-81:82, -81:82, -81:82]
    if t == "stand":
        r = np.hypot(x, z)
        f = np.maximum(r - 38, abs(y - 33) - 6)
        f = np.minimum(f, np.maximum(r - 18, abs(y - 47) - 10))
        for a in [0, 2, 4.3]:
            rad = 30 - 0.22 * y
            f = np.minimum(
                f,
                np.maximum(
                    np.hypot(x - rad * np.cos(a), z - rad * np.sin(a)) - 5.5,
                    abs(y + 11) - 44,
                ),
            )
    else:
        f = (
            np.maximum(np.maximum(abs(x) - 56, abs(z) - 34), abs(y - 28) - 6)
            if t == "desk"
            else (np.sqrt((x / 52) ** 2 + ((y - 21) / 18) ** 2 + (z / 42) ** 2) - 1)
            * 24
        )
        for i in [-1, 1]:
            for j in [-1, 1]:
                if t == "desk":
                    foot = np.maximum(abs(x - i * 48) - 4, abs(z - j * 27) - 5)
                else:
                    foot = (
                        np.hypot(x - i * (30 - 0.08 * y), z - j * (19 - 0.12 * y))
                        - 7
                        - 0.045 * y
                    )
                f = np.minimum(f, np.maximum(foot, abs(y + 9) - 35))
    v, faces, *_ = marching_cubes(-gaussian_filter(f, 1.25), 0, allow_degenerate=False)
    return Mesh((v - 81) / 85, faces[:, ::-1].copy())


def images(tag):
    return {k: out / tag / f"{k}.png" for k in names}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        for t, rot in cases.items():
            tag = "fresh-" + t
            d = out / tag
            d.mkdir(exist_ok=True)
            a = make(t)
            v = Rotation.from_euler("yx", rot, degrees=True).apply(a.vertices)
            v = (v - (v.min(0) + v.max(0)) / 2) * 1.63 / np.ptp(v, axis=0).max()
            m = Mesh(v, a.faces)
            m.save(d / "truth.glb")
            for k, p in images(tag).items():
                z, n = m.render(k, 192)
                g = 70 + 155 * np.clip(n @ [0.42, 0.56, 0.71], 0, 1) + 16 * n[:, :, 2]
                Image.fromarray(
                    np.dstack(
                        [g[:, :, None] * [1.01, 0.93, 0.9], 255 * np.isfinite(z)]
                    ).astype("uint8")
                ).save(p)
        edge49_case.images = images
        sys.argv[1:] = ["fresh-" + t for t in cases]
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        print(viewsculpt.__file__, flush=True)
        edge49_batch.install()
        score.root = out
        for t in cases:
            tag = "fresh-" + t
            r = reconstruct(images(tag), aligned=True, size=192)
            r.save(out / tag / f"{mode}.glb")
            score.audit(tag, mode)

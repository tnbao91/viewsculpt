import runpy
import sys

import general57
import numpy as np
from general57 import Mesh, names
from limb58_run import edge49_batch, reconstruct, root, score
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
from trace59_run import target as out

import viewsculpt

tests = {
    "horse-up": (68, -9),
    "stool": (55, 13),
    "saddle": (48, 7),
    "tripod": (-30, 6),
    "calf": (-19, -7),
}


def images(tag):
    return {k: out / tag / f"{k}.png" for k in names}


def make(t):
    if t in ("horse-up", "cow", "chair", "beast"):
        return Mesh.load(root / t / "truth.glb")
    x, y, z = np.ogrid[-91:92, -91:92, -91:92]
    if t == "stool":
        from limb58_holdout import make as old

        return old(t)
    if t == "tripod":
        f = np.maximum(np.hypot(x, z) - 32, abs(y - 40) - 9)
        for k in range(3):
            a = k * 2 * np.pi / 3
            r = 30 - 0.29 * y
            f = np.minimum(
                f,
                np.maximum(
                    np.hypot(x - r * np.cos(a), z - r * np.sin(a)) - 4.5, abs(y) - 40
                ),
            )
    else:
        f = (np.sqrt((x / 39) ** 2 + ((y - 19) / 21) ** 2 + (z / 55) ** 2) - 1) * 25
        for u in [-1, 1]:
            for v in [-1, 1]:
                f = np.minimum(
                    f,
                    np.maximum(
                        np.hypot(x - u * (25 - 0.07 * y), z - v * (32 - 0.08 * y)) - 7,
                        abs(y + 15) - 35,
                    ),
                )
        if t == "calf":
            f = np.minimum(f, np.sqrt(x * x + (y - 32) ** 2 + (z - 53) ** 2) - 21)
    p, faces, *_ = marching_cubes(-gaussian_filter(f, 1), 0, allow_degenerate=False)
    return Mesh((p - 91) / 96, faces[:, ::-1].copy())


if __name__ == "__main__":
    score.root = out
    if sys.argv[1] == "build":
        for t, angles in tests.items():
            tag = "blind-" + t
            (out / tag).mkdir(exist_ok=True)
            ref = make(t)
            v = Rotation.from_euler("yx", angles, degrees=True).apply(ref.vertices)
            v = (v - (v.min(0) + v.max(0)) / 2) * 1.58 / np.ptp(v, axis=0).max()
            m = Mesh(v, ref.faces)
            m.save(out / tag / "truth.glb")
            for k, p in images(tag).items():
                z, n = m.render(k, 256)
                g = 85 + 124 * np.clip(n @ [0.37, 0.69, 0.62], 0, 1) + 20 * n[:, :, 2]
                Image.fromarray(
                    np.dstack(
                        [g[:, :, None] * [0.97, 1, 1.04], 255 * np.isfinite(z)]
                    ).astype("uint8")
                ).save(p)
        general57.images = images
        sys.argv[1:] = ["blind-" + t for t in tests]
        runpy.run_module("general57_cache256", run_name="__main__")
    else:
        print(viewsculpt.__file__, flush=True)
        edge49_batch.install()
        for t in list(tests)[int(sys.argv[1]) :: 2]:
            tag = "blind-" + t
            mode = sys.argv[2]
            r = reconstruct(images(tag), size=256, aligned=True)
            r.save(out / tag / f"{mode}.glb")
            score.audit(tag, mode)

import runpy
import sys

import general57
import numpy as np
from general57 import Mesh, names
from limb58_run import edge49_batch, out, reconstruct, root, score
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

tests = {
    "table": (22, 9),
    "stool": (-35, -11),
    "bench": (39, 16),
    "hidden": (0, 0),
    "cow": (-27, 15),
    "horse-up": (-22, 8),
    "chair": (41, -8),
    "beast": (16, 10),
}


def images(tag):
    return {k: out / tag / f"{k}.png" for k in names}


def make(t):
    if t in ("horse-up", "cow", "chair", "beast"):
        return Mesh.load(root / t / "truth.glb")
    x, y, z = np.ogrid[-91:92, -91:92, -91:92]
    w = 72 if t == "bench" else 53
    h = 48 if t == "bench" else 69
    f = np.maximum(np.maximum(abs(x) - w, abs(z) - 44), abs(y - h / 2) - 6)
    if t == "stool":
        f = np.maximum(np.hypot(x, z) - 55, abs(y - h / 2) - 7)
    for a in range(3 if t == "stool" else 4):
        u, v = (w - 9) * (1 if a % 2 else -1), 34 * (1 if a < 2 else -1)
        if t == "stool":
            u, v = 35 * np.cos(a * 2 * np.pi / 3), 35 * np.sin(a * 2 * np.pi / 3)
        scale = 1 - y * 0.006 if t == "stool" else 1
        f = np.minimum(
            f, np.maximum(np.hypot(x - u * scale, z - v * scale) - 6, abs(y) - h / 2)
        )
    if t == "hidden":
        f = np.minimum(f, np.maximum(np.hypot(x + 44, z + 34) - 5, abs(y - 12) - 22))
        f = np.where((x < -30) & (z < -20) & (y < -10), 20, f)
    p, faces, *_ = marching_cubes(-gaussian_filter(f, 1), 0, allow_degenerate=False)
    return Mesh((p - 91) / 96, faces[:, ::-1].copy())


if __name__ == "__main__":
    score.root = out
    if sys.argv[1] == "build":
        for t, angles in tests.items():
            tag = "new-" + t
            (out / tag).mkdir(exist_ok=True)
            ref = make(t)
            v = Rotation.from_euler("yx", angles, degrees=True).apply(ref.vertices)
            v = (v - (v.min(0) + v.max(0)) / 2) * 1.67 / np.ptp(v, axis=0).max()
            m = Mesh(v, ref.faces)
            m.save(out / tag / "truth.glb")
            for k, p in images(tag).items():
                z, n = m.render(k, 256)
                g = 85 + 124 * np.clip(n @ [-0.54, 0.52, 0.65], 0, 1) + 20 * n[:, :, 2]
                Image.fromarray(
                    np.dstack(
                        [g[:, :, None] * [0.97, 1, 1.04], 255 * np.isfinite(z)]
                    ).astype("uint8")
                ).save(p)
        general57.images = images
        sys.argv[1:] = ["new-" + t for t in tests]
        runpy.run_module("general57_cache256", run_name="__main__")
    else:
        edge49_batch.install()
        for t in list(tests)[int(sys.argv[1]) :: 3]:
            tag = "new-" + t
            mode = sys.argv[2]
            r = reconstruct(images(tag), size=256, aligned=True)
            r.save(out / tag / f"{mode}.glb")
            score.audit(tag, mode)

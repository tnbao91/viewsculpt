"""Independent poses chosen after freezing .60. Keep these outside development scores."""

import runpy
import sys

import edge49_case
import numpy as np
from general57 import Mesh
from PIL import Image
from scipy.spatial.transform import Rotation
from trace59_blind import edge49_batch, make, names, reconstruct, score
from trace60_run import out

import viewsculpt

cases = {"stool": (31, -6), "horse-up": (24, -11), "calf": (27, 12), "tripod": (61, 14)}


def images(tag):
    return {k: out / tag / f"{k}.png" for k in names}


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        for t, rot in cases.items():
            tag = "test-" + t
            d = out / tag
            d.mkdir(exist_ok=True)
            a = make(t)
            v = Rotation.from_euler("yx", rot, degrees=True).apply(a.vertices)
            v = (v - (v.min(0) + v.max(0)) / 2) * 1.69 / np.ptp(v, axis=0).max()
            m = Mesh(v, a.faces)
            m.save(d / "truth.glb")
            for k, p in images(tag).items():
                z, n = m.render(k, 192)
                g = 70 + 155 * np.clip(n @ [-0.61, 0.48, 0.62], 0, 1) + 16 * n[:, :, 2]
                Image.fromarray(
                    np.dstack(
                        [g[:, :, None] * [1.01, 0.93, 0.9], 255 * np.isfinite(z)]
                    ).astype("uint8")
                ).save(p)
        edge49_case.images = images
        sys.argv[1:] = ["test-" + t for t in cases]
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        print(viewsculpt.__file__, flush=True)
        edge49_batch.install()
        score.root = out
        for t in cases:
            tag = "test-" + t
            r = reconstruct(images(tag), aligned=True, size=192)
            r.save(out / tag / f"{mode}.glb")
            score.audit(tag, mode)

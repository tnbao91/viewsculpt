"""Rotated tests after shipping the wheel. The output is evaluated on the same 192 grid."""

import sys
import time

import general57_cache256 as cache
import numpy as np
from general57 import Mesh, images, reconstruct, root
from general57_score import audit
from PIL import Image
from scipy.spatial.transform import Rotation

import viewsculpt
from viewsculpt import prepare

poses = ["chair", "horse-up", "rocker-arm", "gear", "bimba", "flask"]
if __name__ == "__main__":
    print(viewsculpt.__file__, flush=True)
    mode = sys.argv[1]
    cache.install()
    for i, t in enumerate(poses):
        tag = t + "-256"
        path = root / tag
        if mode == "build":
            path.mkdir(exist_ok=True)
            ref = Mesh.load(root / t / "truth.glb")
            v = Rotation.from_euler(
                "yx", [[-28, 32, 24, -25, 31, -36][i], 12], degrees=True
            ).apply(ref.vertices)
            v = (v - (v.min(0) + v.max(0)) / 2) * 1.64 / np.max(np.ptp(v, axis=0))
            m = Mesh(v, ref.faces)
            m.save(path / "truth.glb")
            for k, p in images(tag).items():
                z, n = m.render(k, 256)
                g = 80 + 137 * np.clip(n @ [-0.47, 0.65, 0.59], 0, 1) + 14 * n[:, :, 2]
                Image.fromarray(
                    np.dstack(
                        [g[:, :, None] * [1.03, 1, 0.94], 255 * np.isfinite(z)]
                    ).astype("uint8")
                ).save(p)
        elif i % 2 == int(mode):
            end = time.monotonic() + 700
            for view in prepare(images(tag), 256, aligned=True):
                g = view.rgb.copy()
                g[~view.mask] = 230
                while not cache.key(g).exists():
                    if time.monotonic() > end:
                        raise TimeoutError(tag)
                    time.sleep(1)
            for key in ["standard", "final"]:
                start = time.monotonic()
                result = reconstruct(
                    images(tag),
                    aligned=True,
                    **({"fusion": "classic"} if key == "standard" else {}),
                )
                result.save(path / f"{key}.glb")
                print(tag, key, time.monotonic() - start, flush=True)
                audit(tag, key)

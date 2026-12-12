"""Do the supplied, quantized images distinguish reflected support layouts?"""

import numpy as np
from axis62_holdout import images, root
from general57 import Mesh
from PIL import Image
from transfer_review import samples

from viewsculpt.metrics import score

t = "check-flat"
m = Mesh.load(root / t / "truth.glb")
r = Mesh(m.vertices * [-1, 1, 1], m.faces[:, ::-1].copy())
r.save(root / "research" / t / "mirror.glb")


def render_rgb(n):
    g = 61 + 169 * np.clip(n @ [-0.49, 0.65, 0.57], 0, 1) + 14 * n[:, :, 2]
    return (g[:, :, None] * [0.86, 0.96, 1.0]).astype("uint8")


errors = []
for (k, (z, n)), (_, (zr, nr)) in zip(samples(m), samples(r)):
    if k in images(t):
        actual = np.asarray(Image.open(images(t)[k]))[:, :, :3]
        mask = np.isfinite(z)
        delta = np.abs(render_rgb(nr).astype(int) - actual)
        print(
            k,
            "mask",
            np.sum(mask ^ np.isfinite(zr)),
            "original rgb differences",
            np.sum(np.any(render_rgb(n) != actual, 2) & mask),
            "mirrored",
            np.sum(np.any(delta, 2) & mask),
            "mean",
            np.mean(delta[mask]),
            "maximum",
            delta[mask].max(),
        )
    else:
        errors.append(score((z, n), (zr, nr))["depth_mae"])
print("novel", np.mean(errors))

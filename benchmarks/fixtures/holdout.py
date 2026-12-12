"""Additional object with asymmetry, undercuts and occlusion."""

import numpy as np
from evaluate import run
from fixtures import OUT, N
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def generate_shell():
    axis = np.linspace(-1, 1, 223, dtype="f")
    x, y, z = axis[:, None, None], axis[None, :, None], axis[None, None, :]
    d = np.hypot((x + 0.18) / 0.56, (y - 0.04) / 0.66)
    # A tilted oval bowl with a small open loop handle.
    body = np.hypot(d, z / 0.34) - 1
    hollow = np.hypot(d / 0.85, (z - 0.36) / 0.45) - 1
    body = np.maximum(body, -hollow)
    loop = (
        np.hypot(np.hypot((x - 0.54) / 0.9, (y + 0.15) / 1.14) - 0.221, z - 0.06)
        - 0.075
    )
    field = np.minimum(body, loop)
    v, f, _, _ = marching_cubes(gaussian_filter(field, 1.12), 0)
    v = v / 111 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    gt = Mesh(v, f.copy())
    folder = OUT / "bowl"
    folder.mkdir(parents=True, exist_ok=True)
    gt.save(folder / "truth.glb")
    for angle in ["front", "left", "back", 37]:
        z, p = gt.render(angle, N)
        lambert = np.maximum(0, p @ np.array([-0.21, 0.72, 0.66]))
        value = 53 + 166 * lambert
        im = Image.fromarray(
            np.dstack([value * 0.95, value, value * 1.04, np.isfinite(z) * 255]).astype(
                "uint8"
            )
        )
        im.save(folder / f"{angle}.png")


if __name__ == "__main__":
    generate_shell()
    run("bowl", "base", ["front"], steps=0, model=None)
    run("bowl", "one", ["front"])
    run("bowl", "three", ["front", "left", "back"])

"""Separate asymmetric test asset. Keep the 37 degree render out of reconstruction."""

import json

import numpy as np
from evaluate import run
from fixtures import OUT, N
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def create():
    axis = np.linspace(-1, 1, 237, dtype=np.float32)
    x, y, z = axis[:, None, None], axis[None, :, None], axis[None, None, :]
    qx = np.abs(x) - 0.655
    qy = np.abs(y) - 0.445
    xy = (
        np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
        + np.minimum(np.maximum(qx, qy), 0)
        - 0.146
    )
    pit = 0.19 * np.exp(-((((x + 0.31) / 0.235) ** 2 + ((y - 0.09) / 0.235) ** 2) ** 2))
    channel = 0.035 * np.exp(-(((x - 0.25 - 0.1 * np.sin(7 * y)) / 0.026) ** 2))
    bumps = sum(
        0.07 * np.exp(-((x - 0.56) ** 2 + (y - k) ** 2) / 0.006)
        for k in [-0.25, 0, 0.25]
    )
    front = 0.245 - pit - channel + bumps
    field = np.maximum(xy, np.maximum(z - front, -0.22 - z))
    v, f, _, _ = marching_cubes(gaussian_filter(field, 2), 0)
    v = v / 118 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    gt = Mesh(v, f.copy())
    folder = OUT / "panel"
    folder.mkdir(parents=True, exist_ok=True)
    gt.save(folder / "truth.glb")
    for angle in ["front", "left", "back", 37]:
        z, p = gt.render(angle, N)
        value = 70 + 140 * np.maximum(0, p @ np.array([0.62, 0.43, 0.65]))
        im = Image.fromarray(
            np.dstack([value, value, value, np.isfinite(z) * 255]).astype("uint8")
        )
        im.save(folder / f"{angle}.png")


def measure():
    folder = OUT / "panel"
    a = (np.arange(N) - (N - 1) * 0.5) * 2 / N
    x, y = np.meshgrid(a, -a)

    def features(key):
        z = Mesh.load(folder / (key + ".glb")).render(size=N)[0]

        def level(m):
            return float(np.median(z[m]))

        top = level((abs(x) < 0.04) & (abs(y) < 0.35))
        return dict(
            pit=top - level((x + 0.31) ** 2 + (y - 0.09) ** 2 < 0.08**2),
            seam=top
            - level((abs(x - 0.25 - 0.1 * np.sin(7 * y)) < 0.006) & (abs(y) < 0.32)),
            bump=level(((x - 0.56) ** 2 + y * y) < 0.025**2) - top,
        )

    results = {k: features(k) for k in ["truth", "base", "one", "three"]}
    print(results)
    (folder / "features.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    create()
    run("panel", "base", ["front"], steps=0, model=None)
    run("panel", "one", ["front"])
    run("panel", "three", ["front", "left", "back"])
    measure()

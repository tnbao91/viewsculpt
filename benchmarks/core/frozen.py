"""A new asset evaluated after building the distribution. No camera 37 in fitting."""

import hashlib
import json

import numpy as np
from evaluate import run
from fixtures import OUT, N
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def main():
    wheel = next((OUT.parents[1] / "dist").glob("*.whl"))
    p = np.linspace(-1, 1, 239, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]
    rim = ((x / 0.77) ** 4 + (y / 0.63) ** 4) ** 0.25
    hollow = np.hypot((x + 0.25) / 0.26, (y - 0.1) / 0.31)
    curve = np.hypot((x - 0.32) / 0.19, (y + 0.19) / 0.24)
    height = (
        0.19
        - 0.235 * np.exp(-(hollow**3))
        - 0.09 * np.exp(-(curve**4))
        + 0.044 * np.exp(-(((curve - 1.29) / 0.15) ** 2))
    )
    field = np.maximum(np.maximum(z - height, -0.18 - z), rim - 1)
    v, f, _, _ = marching_cubes(gaussian_filter(field, 1.3), 0)
    v = v / 119 - 1
    a, b, c = v[f.T]
    if np.sum(a * np.cross(b, c)) < 0:
        f = f[:, ::-1]
    gt = Mesh(v, f.copy())
    folder = OUT / "frozen"
    folder.mkdir(exist_ok=True)
    gt.save(folder / "truth.glb")
    for a in ["front", "left", "back", 37]:
        z, p = gt.render(a, N)
        level = 67 + 150 * np.maximum(0, p @ np.array([-0.64, -0.38, 0.667]))
        Image.fromarray(
            np.dstack([level, level, level, np.isfinite(z) * 255]).astype("uint8")
        ).save(folder / f"{a}.png")
    run("frozen", "base", ["front"], steps=0, model=None)
    run("frozen", "one", ["front"])
    run("frozen", "three", ["front", "left", "back"])
    report = {"wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}
    a = (np.arange(N) - (N - 1) / 2) * 2 / N
    x, y = np.meshgrid(a, -a)
    for key in ["truth", "base", "one", "three"]:
        z = Mesh.load(folder / (key + ".glb")).render(size=N)[0]

        def sample(cx, cy):
            return np.median(z[(x - cx) ** 2 + (y - cy) ** 2 < 0.04**2])

        top = sample(0.1, 0.44)
        report[key] = dict(
            deep=top - sample(-0.25, 0.1),
            shallow=top - sample(0.32, -0.19),
            ridge=sample(0.32, 0.12) - top,
        )
    (folder / "features.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()

"""Reuse the existing panel measurement regions to test depth and sign."""

import csv
import os

import numpy as np
from model_audit import DIR, OUT, N, inputs, tags
from research_maps import predict

from viewsculpt import Mesh


def measure(obj):
    axis = (np.arange(N) - (N - 1) / 2) * 2 / N
    x, y = np.meshgrid(axis, -axis)
    z = obj.render(size=N)[0]
    base = np.median(z[(abs(x) < 0.04) & (abs(y) < 0.35)])
    pit = base - np.median(z[(x + 0.31) ** 2 + (y - 0.09) ** 2 < 0.08**2])
    seam = base - np.median(
        z[(abs(x - 0.25 - 0.1 * np.sin(7 * y)) < 0.006) & (abs(y) < 0.32)]
    )
    bump = np.median(z[(x - 0.56) ** 2 + y * y < 0.025**2]) - base
    return [pit, seam, bump]


if __name__ == "__main__":
    with (DIR / "panel-depth.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["variant", "pit", "seam", "bump"])
        for key, path in [
            ("target", OUT / "panel/truth.glb"),
            ("legacy", DIR / "panel-legacy.glb"),
            ("guard", DIR / "panel-guard.glb"),
            ("normals", DIR / "normals/panel.glb"),
            ("front", DIR / "front/panel.glb"),
        ]:
            values = measure(Mesh.load(path))
            print(key, np.round(values, 3))
            w.writerow([key, *values])
    for tag in tags:
        truth = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        view = inputs(truth)[0]
        predict(view, os.environ["VIEWSCULPT_MODEL"])
        print(tag, np.mean(view.normal[view.mask, 2] > 0.95))

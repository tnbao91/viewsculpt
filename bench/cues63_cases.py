"""Paired mirrored views, new tilted supports and hard negatives."""

import runpy
import sys
from pathlib import Path

import axis62_holdout as old
import edge49_case
import numpy as np
from axis62_run import known as previous
from axis62_run import source as archived
from general57 import Mesh, names
from PIL import Image

root = Path("audit/cues63")
known = previous + list(old.cases)
cases = {
    "pair-east": (4, 34, 0, 51, 6, 0.0, False, 0.52),
    "pair-west": (4, 34, 0, 51, 6, 0.0, True, 0.52),
    "pair-sun": (4, 37, 0, 55, 6, 0.0, False, -0.58),
    "pair-shade": (4, 37, 0, 55, 6, 0.0, True, -0.58),
    "pair-high": (4, 36, 0, 50, 5, 0.0, False, 0.06),
    "pair-low": (4, 36, 0, 50, 5, 0.0, True, 0.06),
    "pair-clear": (4, 25, 0, 51, 5, 0.0, True, 0.54),
    "pair-tilt": (4, 21, 11, 43, 5, 0.14, True, 0.51),
    "pair-penta": (5, 28, -6, 51, 4, 0.06, False, -0.55),
    "pair-slot": (3, 48, 8, 49, 5, 0.09, False, 0.43),
}


def images(t):
    return {k: root / t / (k + ".png") for k in names} if t in cases else archived(t)


if __name__ == "__main__":
    for t, (k, yaw, tilt, r, w, s, flip, light) in cases.items():
        key = "check-notch" if t == "pair-slot" else t
        old.cases[key] = (k, yaw, tilt, r, r, w, s)
        m = old.make(key)
        if flip:
            m = Mesh(m.vertices * [-1, 1, 1], m.faces[:, ::-1].copy())
        d = root / t
        d.mkdir(exist_ok=True)
        m.save(d / "truth.glb")
        for name, p in images(t).items():
            z, n = m.render(name, 192)
            g = 54 + 173 * np.clip(n @ [light, 0.51, 0.635], 0, 1) + 19 * n[:, :, 2]
            Image.fromarray(
                np.dstack(
                    [g[:, :, None] * [0.98, 0.91, 0.84], 255 * np.isfinite(z)]
                ).astype("uint8")
            ).save(p)
    edge49_case.images = images
    sys.argv[1:] = list(cases)
    runpy.run_module("edge49_batch", run_name="__main__")

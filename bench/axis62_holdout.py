"""Separate generated solids, including nonuniform supports and a negative control."""

import runpy
import sys
from pathlib import Path

import edge49_case
import numpy as np
from general57 import Mesh, names
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

root = Path("audit/axis62")
cases = {
    "check-four": (4, 19, 7, 49, 49, 5, 0.09),
    "check-three": (3, 47, -10, 42, 42, 4, 0.18),
    "check-oval": (3, 0, 13, 53, 39, 6, 0.10),
    "check-five": (5, 27, 5, 55, 55, 4, 0.07),
    "check-lean": (4, -21, -12, 40, 40, 5, 0.16),
    "check-offset": (3, 36, 4, 46, 46, 5, 0.14),
    "check-notch": (3, 57, -7, 48, 48, 5, 0.18),
    "check-flat": (4, 32, 0, 53, 53, 6, 0.0),
}


def make(tag):
    k, yaw, tilt, rx, rz, r, slope = cases[tag]
    x, y, z = np.ogrid[-75:76, -75:76, -75:76]
    f = np.maximum((np.hypot(x / rx, z / rz) - 1) * min(rx, rz), abs(y - 36) - 7.0)
    if tag == "check-notch":
        f = np.maximum(f, 14 - np.hypot(x, z))
    for i in range(k):
        angle = 2 * np.pi * i / k + (0.22 if tag == "check-offset" and i == 1 else 0)
        u = (rx * 0.68 - y * slope) * np.cos(angle)
        v = (rz * 0.68 - y * slope) * np.sin(angle)
        f = np.minimum(f, np.maximum(np.hypot(x - u, z - v) - r, abs(y + 7) - 42))
    v, faces, *_ = marching_cubes(-gaussian_filter(f, 1.05), 0, allow_degenerate=False)
    v = Rotation.from_euler("yx", [yaw, tilt], degrees=True).apply(v - 75)
    v = (v - (v.min(0) + v.max(0)) / 2) * 1.59 / np.ptp(v, axis=0).max()
    return Mesh(v, faces[:, ::-1].copy())


def images(t):
    return {k: root / t / (k + ".png") for k in names}


if __name__ == "__main__":
    for i, t in enumerate(cases):
        (root / t).mkdir(exist_ok=True)
        m = make(t)
        m.save(root / t / "truth.glb")
        for k, p in images(t).items():
            z, n = m.render(k, 192)
            gray = (
                61
                + 169 * np.clip(n @ [0.49 * (-1) ** i, 0.65, 0.57], 0, 1)
                + 14 * n[:, :, 2]
            )
            Image.fromarray(
                np.dstack(
                    [gray[:, :, None] * [0.86, 0.96, 1.0], 255 * np.isfinite(z)]
                ).astype("uint8")
            ).save(p)
    edge49_case.images = images
    sys.argv[1:] = list(cases)
    runpy.run_module("edge49_batch", run_name="__main__")

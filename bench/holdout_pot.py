"""Asymmetric vessel with open handle and tapering spout, reserved for transfer checks."""

import numpy as np
from model_audit import DIR
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def make():
    t = np.linspace(-1, 1, 201, dtype="f")
    x, y, z = np.meshgrid(t, t, t, indexing="ij")
    c, s = np.cos(0.59), np.sin(0.59)
    u, w = x * c - z * s, z * c + x * s
    body = np.sqrt((u / 0.515) ** 2 + ((y + 0.09) / 0.43) ** 2 + (w / 0.45) ** 2) - 1
    rim = np.hypot(np.hypot(u, w) - 0.297, y - 0.256) - 0.034
    lid = np.sqrt((u / 0.32) ** 2 + ((y - 0.27) / 0.089) ** 2 + (w / 0.32) ** 2) - 1
    knob = np.hypot(np.hypot(u, w), y - 0.392) - 0.073
    handle = np.hypot(np.hypot((u + 0.53) * 1.12, y + 0.045) - 0.31, w) - 0.058
    spout = np.full_like(x, 2.0)
    for a in np.linspace(0, 1, 36):
        spout = np.minimum(
            spout,
            np.hypot(np.hypot(u - 0.32 - 0.56 * a, y + 0.14 - 0.49 * a * a), w)
            - (0.175 - 0.1 * a),
        )
    field = np.minimum.reduce([body * 0.44, rim, lid * 0.09, knob, handle, spout])
    v, f, *_ = marching_cubes(-field, 0, allow_degenerate=False)
    v = v / 100.0 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    make().save(DIR / "pot-truth.glb")

"""New plain cylinders with signed surface features and a painted control."""

import sys

import numpy as np
from inset_case import Mesh, pics, verify, viewsculpt
from inset_case import angles as original
from inset_case import model as previous
from inset_case import out as base
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

out = base.parent / "oblique43"
# yaw, tilt, amplitude, height, two scales, falloff
cases = {
    "lean": (112, -0.62, -0.048, 0.062, 0.14, 0.068, 2),
    "diagonal": (-53, 0.76, -0.061, -0.043, 0.164, 0.065, 2),
    "oval": (32, -0.44, 0.051, 0.08, 0.138, 0.084, 2),
    "scoop": (143, -0.86, -0.055, 0.144, 0.171, 0.073, 2),
    "bump": (-118, 0.56, 0.047, -0.105, 0.166, 0.065, 2),
    "slot": (-161, 0.29, -0.04, 0.031, 0.118, 0.061, 4),
}
angles = {**original, **{k: v[0] for k, v in cases.items()}}


def model(tag):
    if tag not in cases:
        return previous(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] + 0.048, t[None, :, None], t[None, None, :] - 0.091
    a = np.deg2rad(angles[tag])
    u, v = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)
    d = np.maximum(np.hypot(x, z) - 0.516, abs(y) - 0.561)
    _, b, amp, height, sy, sx, p = cases[tag]
    t = (y - height) * np.cos(b) - v * np.sin(b)
    w = (y - height) * np.sin(b) + v * np.cos(b)
    if tag in ("scoop", "bump"):
        # Taper and a quarter-round bevel absent during fitting development.
        sx = sx * np.clip(1 + 0.21 * t / sy, 0.5, 1.5)
        a, c = np.hypot(x, z) - 0.474, abs(y) - 0.519
        d = (
            np.minimum(np.maximum(a, c), 0)
            + np.hypot(np.maximum(a, 0), np.maximum(c, 0))
            - 0.042
        )
    d -= amp * np.exp(-(((u - 0.51) / 0.19) ** 2) - (t / sy) ** p - (w / sx) ** 2)
    d = gaussian_filter(d, 1.08)
    verts, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    verts = verts.astype(float) / 96 - 1
    a, b, c = verts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(verts, f)


if __name__ == "__main__":
    assert "/inset/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        o = model(tag)
        print(tag, verify(o, None), flush=True)
        result = viewsculpt.reconstruct(
            pics(tag, o), size=192, aligned=True, fusion="clay", cache=out / "cache"
        )
        result.save(out / f"{tag}.glb")
        print(tag, verify(result.mesh, None), result.report.get("imprint"), flush=True)

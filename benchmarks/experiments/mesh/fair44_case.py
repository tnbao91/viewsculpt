"""Held-out bent channels with varying curvature and noncentral placement."""

import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from tilt_case import Mesh, pics, verify, viewsculpt
from tilt_case import model as old
from tilt_case import out as previous

out = previous.parent / "fair44"
fresh = {"arc": (68, -0.122, 0.63, -0.06), "hook": (-151, 0.176, -0.51, 0.044)}


def model(tag):
    if tag not in fresh:
        return old(tag)
    angle, height, tilt, amp = fresh[tag]
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] - 0.083, t[None, :, None], t[None, None, :] + 0.049
    a = np.deg2rad(angle)
    u = x * np.cos(a) + z * np.sin(a)
    v = z * np.cos(a) - x * np.sin(a)
    s = (y - height) * np.cos(tilt) - v * np.sin(tilt)
    w = (y - height) * np.sin(tilt) + v * np.cos(tilt)
    w = w - 0.027 * np.sin(s * 10) ** 2
    d = np.maximum(np.hypot(x, z) - 0.463, abs(y) - 0.607)
    d -= amp * np.exp(-(((u - 0.46) / 0.145) ** 2) - (w / 0.071) ** 2 - (s / 0.13) ** 4)
    vertices, f, *_ = marching_cubes(
        gaussian_filter(d, 1.13), 0, allow_degenerate=False
    )
    vertices = vertices.astype(float) / 96 - 1
    a, b, c = vertices[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(vertices, f)


if __name__ == "__main__":
    from viewsculpt import imprint

    assert "/oblique43/final/isolate/" in viewsculpt.__file__
    before = imprint.refine

    def capture(m, vs):
        m.save(out / f"{tag}-raw.glb")
        return before(m, vs)

    imprint.refine = capture
    for tag in sys.argv[1:]:
        o = model(tag)
        print(tag, verify(o, None), flush=True)
        res = viewsculpt.reconstruct(
            pics(tag, o), size=192, aligned=True, fusion="clay", cache=out / "cache"
        )
        res.save(out / f"{tag}.glb")
        print(tag, res.report["imprint"], flush=True)

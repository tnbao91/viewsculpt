"""Blind five-image cases for audit.34. Retain pre-correction geometry for comparison."""

import sys
import tempfile

import numpy as np
from arch_fixture import pics
from band_unseen import model
from body_build import verify
from hidden_score import Mesh, root
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt
from viewsculpt import basin

out = root.parent / "basin/release"


def fixture(tag):
    if tag in ("tripod", "planter", "cabinet"):
        return model(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] - 0.063, t[None, :, None], t[None, None, :] + 0.042
    radial = x * x + z * z
    outer, rim, inner = {
        "cup": (0.57, 0.24, 0.414),
        "dish": (0.73, 0.16, 0.639),
        "flatbase": (0.66, 0.27, 0.53),
    }[tag]
    center = 0.31
    d = np.maximum(np.sqrt(radial + (y - center) ** 2) - outer, y - rim)
    hole = np.sqrt(radial + (y - center) ** 2) - inner
    if tag == "flatbase":
        hole = np.maximum(hole, -0.03 - y)
    d = np.maximum(d, -hole)
    d = gaussian_filter(d, 1.1)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


def build(tag):
    obj = fixture(tag)
    print(tag, verify(obj, None), flush=True)
    real = basin.checked

    def capture(m, views):
        m.save(out / f"{tag}-before.glb")
        return real(m, views)

    basin.checked = capture
    try:
        with tempfile.TemporaryDirectory() as cache:
            r = viewsculpt.reconstruct(
                pics(obj),
                aligned=True,
                size=192,
                fusion="clay",
                cache=out.parent / "prediction" if tag == "vessel" else cache,
            )
        r.save(out / f"{tag}.glb")
        print(tag, r.report["basin"], verify(r.mesh, None), flush=True)
    finally:
        basin.checked = real


if __name__ == "__main__":
    assert "/basin/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        build(tag)

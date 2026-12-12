"""Tests for non-spherical cavities. Only the five renders enter reconstruction."""

import sys

import numpy as np
from basin_fresh import Mesh, fixture, pics, root, verify, viewsculpt
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

out = root.parent / "meridian/release"


def shape(tag):
    if tag == "flatbase":
        return fixture(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] - 0.035, t[None, :, None], t[None, None, :] + 0.075
    r = np.hypot(x, z)
    rim = 0.295
    d = np.maximum(np.sqrt(r * r + (y - 0.355) ** 2) - 0.692, y - rim)
    if tag == "flared":
        floor = -0.072 + 0.367 * (np.hypot(x + 0.044, z - 0.009) / 0.508) ** 2.25
    elif tag == "taper":
        floor = np.maximum(-0.128, rim + 1.68 * (r - 0.542))
    elif tag == "curve":
        floor = -0.086 + 0.381 * (r / 0.54) ** 3.5
    elif tag == "offset":
        floor = np.maximum(-0.1, rim + 2 * (np.hypot(x - 0.058, z + 0.021) - 0.49))
    elif tag == "drum":
        d = np.maximum(r - 0.625, abs(y - 0.02) - 0.275)
        floor = np.maximum(-0.11, rim + 1.36 * (r - 0.515))
    elif tag == "vertical":
        d = np.maximum(r - 0.615, abs(y - 0.02) - 0.275)
        floor = -0.135
        d = np.maximum(d, np.minimum(0.49 - r, y - floor))
        floor = None
    else:
        raise KeyError(tag)
    if floor is not None:
        d = np.maximum(d, (y - floor) * 0.52)
    d = gaussian_filter(d, 1.12)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    assert "/shell/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        o = shape(tag)
        assert o.render("top", 192)[0][89, 99] < 0
        print(tag, verify(o, None), flush=True)
        res = viewsculpt.reconstruct(
            pics(o), aligned=True, size=192, fusion="clay", cache=out.parent / "cache"
        )
        res.save(out / f"{tag}-before.glb")
        print(tag, res.report["basin"], verify(res.mesh, None), flush=True)
        for file in (out.parent / "cache").glob("*.npz"):
            file.unlink()

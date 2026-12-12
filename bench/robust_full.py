"""End-to-end rerun and independent geometry controls for the shell proposal."""

import sys

import numpy as np
from meridian_cases import Mesh, pics, root, verify, viewsculpt
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import basin

out = root.parent / "robust/release"


knobs = {
    "cone": [(0.607, 0)],
    "stud": [(0, 0.538)],
    "left": [(-0.538, 0)],
    "twin": [(0, 0.538), (0, -0.538)],
}


def fixture(tag):
    t = np.linspace(-1, 1, 193, dtype="f")
    if tag == "cone":
        x, y, z = t[:, None, None] - 0.035, t[None, :, None], t[None, None, :] + 0.075
        r = np.hypot(x, z)
        d = np.maximum(np.sqrt(r * r + (y - 0.355) ** 2) - 0.692, y - 0.295)
        floor = np.maximum(-0.128, 0.295 + 1.68 * (r - 0.542))
        d = np.maximum(d, (y - floor) * 0.52)
        level = 0.035
    else:
        level = -0.045
        x, y, z = t[:, None, None] - 0.078, t[None, :, None], t[None, None, :] - 0.051
        r = np.hypot(x, z)
        rim = 0.228
        d = np.maximum(np.sqrt(r * r + (y - 0.286) ** 2) - 0.639, y - rim)
        u = np.hypot(x - 0.046, z + 0.026) / 0.452
        floor = -0.108 + 0.336 * (0.45 * u**2 + 0.55 * u**3)
        d = np.maximum(d, (y - floor) * 0.55)
    for dx, dz in knobs[tag]:
        d = np.minimum(
            d, np.sqrt((x - dx) ** 2 + (y - level) ** 2 + (z - dz) ** 2) - 0.064
        )
    field = gaussian_filter(d, 1.0)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(field), 1e-5), field), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


solve = basin.solve


def capture(m, vs):
    m.save(out.parent / f"{tag}-raw.glb")
    return solve(m, vs)


if __name__ == "__main__":
    assert "/robust/final/isolate/" in viewsculpt.__file__
    basin.solve = capture
    for tag in sys.argv[1:]:
        o = fixture(tag)
        print(tag, verify(o, None), flush=True)
        res = viewsculpt.reconstruct(
            pics(o),
            aligned=True,
            size=192,
            fusion="clay",
            cache=root.parent / "patch/cache" if tag == "stud" else out.parent / tag,
        )
        print(tag, res.report["basin"], verify(res.mesh, None), flush=True)
        res.save(out / f"{tag}.glb")

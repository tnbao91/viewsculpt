"""New light direction and wall profile, measured only after packing the wheel."""

import basin_fresh as run
import numpy as np
from arch_fixture import names
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

out = run.out.parents[1] / "shell/release"


def vessel(tag):
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] + 0.09, t[None, :, None], t[None, None, :] - 0.08
    r = np.sqrt(x * x + z * z + (y - 0.365) ** 2)
    d = np.maximum(np.maximum(r - 0.668, y - 0.271), 0.51 - r)
    d = gaussian_filter(d, 0.9)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return run.Mesh(v, f)


def light(m):
    views = {}
    for k in names:
        z, N = m.render(k, 192)
        g = 57 + np.maximum(0, N @ [76.0, -56.0, 108.0]) + 7 * N[:, :, 2]
        views[k] = Image.fromarray(
            np.dstack([g, g, g, np.isfinite(z) * 255]).astype("uint8")
        )
    return views


if __name__ == "__main__":
    assert "/shell/final/isolate/" in run.viewsculpt.__file__
    run.out = out
    run.fixture = vessel
    run.pics = light
    run.build("vessel")

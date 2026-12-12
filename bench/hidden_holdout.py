"""Previously unused test fixtures with a curved tabletop, splayed feet and concealed pads."""

import sys

import numpy as np
from arch_fixture import pics
from hidden_score import root
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from viewsculpt import Mesh


def table(pads):
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None], t[None, :, None], t[None, None, :]
    d = (
        np.sqrt((x / 0.612) ** 2 + ((y - 0.202) / 0.427) ** 2 + (z / 0.569) ** 2) - 1
    ) * 0.45
    for i in [-1, 1]:
        for j in [-1, 1]:
            h = np.clip((0.04 - y) / 0.524, 0, 1)
            u = x * i - (0.322 + 0.037 * h)
            v = z * j - (0.28 + 0.056 * h)
            radius = 0.14 - 0.03 * h
            foot = (
                np.sqrt(u**2 + (v * 0.92) ** 2 + (y - 0.04 + h * 0.524) ** 2) - radius
            )
            if pads:
                foot = np.minimum(
                    foot,
                    np.sqrt(
                        (u + 0.083) ** 2 + (v + 0.086) ** 2 + ((y + 0.33) * 0.74) ** 2
                    )
                    - 0.076,
                )
            d = np.minimum(d, foot)
    d = gaussian_filter(d, 1.35)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    import viewsculpt

    version = sys.argv[1]
    assert f"/{version}/final/isolate/" in viewsculpt.__file__
    for tag in ["table", "pads"]:
        obj = table(tag == "pads")
        res = viewsculpt.reconstruct(pics(obj), aligned=True, size=192, fusion="clay")
        res.save(
            root / "release" / f"{tag}.glb"
            if version == "hidden"
            else root / f"{tag}-0.glb"
        )
        print(
            tag,
            res.report.get("inner"),
            res.report.get("arches", {}).get("reason"),
            flush=True,
        )

"""New plain cylinders with signed surface features and a painted control."""

import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from wall_case import (
    Mesh,
    verify,
    viewsculpt,
)
from wall_case import model as prior
from wall_case import out as base
from wall_case import pics as render

out = base.parent / "inset"
angles = {"dimple": -19, "button": 54, "paint": -19, "slant": -124}


def model(tag):
    if tag not in angles:
        return prior(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] + 0.048, t[None, :, None], t[None, None, :] - 0.091
    a = np.deg2rad(angles[tag])
    u, v = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)
    d = np.maximum(np.hypot(x, z) - 0.516, abs(y) - 0.561)
    if tag == "slant":
        b = 0.38
        t = (y + 0.096) * np.cos(b) - v * np.sin(b)
        w = (y + 0.096) * np.sin(b) + v * np.cos(b)
        d += 0.051 * np.exp(
            -(((u - 0.51) / 0.19) ** 2) - (t / 0.132) ** 2 - (w / 0.075) ** 2
        )
    if tag == "dimple":
        d = np.maximum(
            d, 0.172 - np.sqrt((u - 0.63) ** 2 + (v * 0.87) ** 2 + (y - 0.102) ** 2)
        )
    elif tag == "button":
        d = np.minimum(
            d,
            np.sqrt((u - 0.416) ** 2 + (v * 0.88) ** 2 + ((y + 0.053) * 1.14) ** 2)
            - 0.157,
        )
    d = gaussian_filter(d, 1.08)
    verts, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    verts = verts.astype(float) / 96 - 1
    a, b, c = verts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(verts, f)


def pics(tag, o):
    data = render(o)
    if tag == "paint":
        src = render(model("dimple"))["right"]
        # Counterexample: copy only the local intensity pattern, not the silhouette.
        xy = np.asarray(data["right"]).copy()
        xy[65:108, 82:135, :3] = np.asarray(src)[65:108, 82:135, :3]
        data["right"] = Image.fromarray(xy)
    return data


if __name__ == "__main__":
    assert "/wall/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        o = model(tag)
        print(tag, verify(o, None), flush=True)
        result = viewsculpt.reconstruct(
            pics(tag, o), size=192, aligned=True, fusion="clay", cache=out / "cache"
        )
        result.save(out / f"{tag}.glb")
        print(tag, verify(result.mesh, None), result.report.get("basin"), flush=True)

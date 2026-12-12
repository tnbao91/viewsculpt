"""Independent handles with a flared base or variable thickness."""

import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from wall_case import Mesh, pics, verify, viewsculpt
from wall_case import model as old
from wall_case import out as previous
from wall_region import setup as old_setup

out = previous.parent / "join45"
dst = out / "release"
fresh = {
    "loop": (-122, 0.451, -0.046, 0.273, 0.068),
    "flare": (51, 0.431, -0.032, 0.264, 0.069),
    "taper": (-28, 0.484, 0.058, 0.248, 0.077),
    "offset": (137, 0.412, 0.056, 0.288, 0.081),
}
tags = ["ridge", "groove", "case", "jug", "cup", "turn", "back", "short", *fresh]


def setup(tag):
    if tag in fresh:
        a, r, h, b, w = fresh[tag]
        return -0.072, 0.029, a, r, h, b, w
    cx, cz, angle, r = old_setup(tag)
    return (
        cx,
        cz,
        angle,
        r,
        *{
            "cup": (0.045, 0.291, 0.076),
            "turn": (0.045, 0.291, 0.076),
            "back": (0.045, 0.291, 0.076),
            "short": (0, 0.23, 0.059),
            "jug": (0.018, 0.222, 0.071),
        }.get(tag, (-0.027, 0.281, 0.082)),
    )


def model(tag):
    if tag not in fresh:
        return old(tag)
    cx, cz, angle, r, h, b, w = setup(tag)
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] - cx, t[None, :, None], t[None, None, :] - cz
    u = x * np.cos(np.deg2rad(angle)) + z * np.sin(np.deg2rad(angle))
    v = z * np.cos(np.deg2rad(angle)) - x * np.sin(np.deg2rad(angle))
    d = np.maximum(np.hypot(x, z) - r, abs(y) - 0.522)
    if tag == "offset":
        v = v - 0.052
    if tag == "taper":
        w = w * (1 + 0.47 * (y - h))
    if tag == "flare":
        w = w * (1 + 0.32 * np.exp(-(((u - r) / 0.063) ** 2)))
    tube = np.hypot(np.hypot(u - r + 0.014, y - h) - b, v) - w
    if tag == "loop":
        # Oval handle displaced tangentially relative to the vessel axis.
        v = v + 0.037
        g = np.abs(y - h) - 0.092
        zeta = u - r - 0.039
        arc = (
            np.hypot(np.maximum(zeta, 0), np.maximum(g, 0))
            + np.minimum(np.maximum(g, zeta), 0)
            - 0.181
        )
        tube = np.hypot(arc, v) - w
    d = np.minimum(d, np.maximum(tube, r - 0.031 - u))
    verts, f, *_ = marching_cubes(gaussian_filter(d, 0.94), 0, allow_degenerate=False)
    verts = verts.astype(float) / 96 - 1
    a, b, c = verts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(verts, f)


def baseline(tag):
    if tag in fresh:
        return out / f"{tag}.glb"
    root = "fair44" if tag in ("groove", "ridge") else "wall"
    return out.parent / f"{root}/release/{tag}.glb"


def cache(tag):
    if tag in fresh:
        return out / "cache"
    if tag in ("ridge", "groove", "case", "short"):
        return out.parent / "grip/case"
    return out.parent / f"handle/{tag}"


if __name__ == "__main__":
    assert "/fair44/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        o = model(tag)
        print(tag, verify(o, None), flush=True)
        result = viewsculpt.reconstruct(
            pics(o), size=192, aligned=True, fusion="clay", cache=cache(tag)
        )
        result.save(out / f"{tag}.glb")
        print(tag, verify(result.mesh, None), result.report.get("grip"), flush=True)

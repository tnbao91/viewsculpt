"""Direct shell stage stress test with known, smooth, spatially varying depth errors."""

import csv
import sys

import numpy as np
from patch_full import Mesh, out, verify, viewsculpt
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from transfer_review import names, samples

from viewsculpt.basin import solve
from viewsculpt.images import prepare
from viewsculpt.metrics import score
from viewsculpt.shell import candidate, rebuild


def object_pair(radius, opening, power, depth):
    t = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = t[:, None, None] + 0.046, t[None, :, None], t[None, None, :] - 0.021
    rim = 0.26
    wall = np.sqrt(x * x + (y - 0.32) ** 2 + z * z) - radius
    r = np.hypot(x + 0.028, z - 0.015)
    a = r / opening
    floor = rim - depth + depth * a**power

    def mesh(profile):
        d = np.maximum(wall, np.maximum(y - rim, (y - profile) * 0.55))
        d = gaussian_filter(d, 1.0)
        v, f, *_ = marching_cubes(
            np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
        )
        v = v.astype(float) / 96 - 1
        p, q, c = v[f.T]
        if (p * np.cross(q, c)).sum() < 0:
            f = f[:, ::-1].copy()
        return Mesh(v, f)

    error = 0.089 * np.clip(1 - a * a, 0, 1) + 0.065 * np.exp(
        -(((a - 0.78) / 0.14) ** 2)
    ) * np.sin(7 * np.arctan2(x + 0.028, z - 0.015))
    damaged = mesh(floor + error)
    if mode in ("rim", "rim_only"):
        v = damaged.vertices
        # Smooth downward dip at the lip, shared across every light.
        v[:, 1] -= (
            0.054
            * np.exp(
                -(((v[:, 0] + 0.046) / 0.18) ** 2)
                - ((v[:, 2] - 0.021 - radius * 0.9) / 0.14) ** 2
            )
            * np.clip((v[:, 1] - 0.04) / 0.2, 0, 1)
        )
    return mesh(floor), damaged


def inputs(o, light):
    images = {}
    for k in names:
        d, N = o.render(k, 192)
        g = 65 + np.maximum(0, N @ light) + 12 * N[:, :, 2]
        images[k] = Image.fromarray(
            np.dstack([g, g, g, np.isfinite(d) * 255]).astype("uint8")
        )
    return prepare(images, 192, aligned=True)


def measure(o, m):
    a = dict(samples(o))
    results = {k: score(a[k], p) for k, p in samples(m)}
    return [results["top"]["depth_mae"]] + [
        np.mean([r[key] for k, r in results.items() if k not in names])
        for key in ("depth_mae", "normal_deg")
    ]


assert "/patch/final/isolate/" in viewsculpt.__file__
mode = sys.argv[1] if len(sys.argv) > 1 else "stress"
with (out / (mode + ".csv")).open("w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "radius",
            "opening",
            "power",
            "depth",
            "light",
            "result",
            "old_top",
            "old_novel",
            "old_angle",
            "new_top",
            "new_novel",
            "new_angle",
        ]
    )
    for params in [
        (0.58, 0.42, 1.8, 0.295),
        (0.66, 0.51, 2.6, 0.39),
        (0.73, 0.535, 3.2, 0.43),
    ]:
        o, m = object_pair(*params)
        verify(o, 2)
        verify(m, 2)
        initial = measure(o, m)
        for light in [[74, -51, 97], [-39, 71, 81]]:
            try:
                vs = inputs(o, light)
                if mode == "bypass":
                    b, _, _ = candidate(vs)
                    info = dict(method="unfiltered")
                else:
                    b, info = (solve if mode in ("pipeline", "rim") else rebuild)(m, vs)
                verify(b, 2)
                result = info.get("method", "spherical")
            except ValueError as exc:
                b = m
                result = str(exc)
            scores = np.round(initial + measure(o, b), 4)
            w.writerow([*params, light, result, *scores])
            print(params, light, result, scores, flush=True)

"""Unseen objects for the frozen audit.33 wheel, using five rendered views each."""

import sys
import tempfile

import numpy as np
from arch_fixture import pics
from body_build import verify
from hidden_score import Mesh, distances, probes, root
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt
from viewsculpt import inner

dst = root.parent / "band/unseen"


def model(tag):
    grid = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = grid[:, None, None], grid[None, :, None], grid[None, None, :]
    if tag == "cabinet":
        ax, ay, az = abs(x) - 0.58, abs(y - 0.225) - 0.246, abs(z) - 0.372
        d = (
            np.sqrt(sum(np.maximum(a, 0) ** 2 for a in [ax, ay, az]))
            + np.minimum(np.maximum(np.maximum(ax, ay), az), 0)
            - 0.065
        )
        for height in [0.11, 0.34]:
            d = np.minimum(
                d, np.sqrt(x * x + (y - height) ** 2 + (z - 0.468) ** 2) - 0.075
            )
    else:
        r = np.sqrt(x * x + z * z)
        d = np.maximum(np.sqrt(r * r + (y - 0.50) ** 2) - 0.645, y - 0.48)
        d = np.maximum(d, 0.53 - np.sqrt(r * r + (y - 0.50) ** 2))
    centers = (
        [(i * 0.417, j * 0.26) for i in [-1, 1] for j in [-1, 1]]
        if tag == "cabinet"
        else [(i * 0.254, j * 0.254) for i in [-1, 1] for j in [-1, 1]]
    )
    if tag == "tripod":
        centers = [(0, 0.319), (0.28, -0.174), (-0.28, -0.174)]
    for a, b in centers:
        t = np.clip((0.09 - y) / 0.54, 0, 1)
        u = x - a * (1 + 0.13 * t)
        v = z - b * (1 + 0.10 * t)
        w = y - 0.09 + 0.54 * t
        foot = np.sqrt(u**2 + v**2 + w**2) - (0.13 - 0.032 * t)
        d = np.minimum(d, foot)
    d = gaussian_filter(d, 1.15)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


def build(tag):
    obj = model(tag)
    print(tag, verify(obj, None), flush=True)
    obj.save(dst / f"{tag}-ref.glb")
    real = inner.refine

    def record(m, vs):
        m.save(dst / f"{tag}-input.glb")
        return real(m, vs)

    inner.refine = record
    try:
        with tempfile.TemporaryDirectory() as cache:
            res = viewsculpt.reconstruct(
                pics(obj), size=192, aligned=True, fusion="clay", cache=cache
            )
    finally:
        inner.refine = real
    res.save(dst / f"{tag}.glb")
    b = Mesh.load(dst / f"{tag}.glb")
    print(tag, res.report.get("inner", "skipped"), verify(b, None), flush=True)
    p, s = probes(obj, 8393, 80000)
    print(
        tag,
        "hidden",
        (~s).sum(),
        distances(b, p[~s]).mean(),
        "visible",
        distances(b, p[s]).mean(),
        flush=True,
    )


if __name__ == "__main__":
    assert "/band/final/isolate/" in viewsculpt.__file__
    dst.mkdir(exist_ok=True)
    for tag in sys.argv[1:]:
        build(tag)

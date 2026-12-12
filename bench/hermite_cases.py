"""Independent shapes with rounded, flattened and offset features."""

import sys

import numpy as np
from arch_cases import folder
from arch_fixture import pics
from freeform import Mesh, review, samples, verify
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt
from viewsculpt import prepare
from viewsculpt.arches import detect
from viewsculpt.clay import bilateral

out = folder.parent / "hermite"


def fixture(tag):
    grid = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = grid[:, None, None], grid[None, :, None], grid[None, None, :]

    def egg(a, b, c, u, v, w):
        return (
            np.sqrt(((x - a) / u) ** 2 + ((y - b) / v) ** 2 + ((z - c) / w) ** 2) - 1
        ) * min(u, v, w)

    offset = 0.062 if tag == "lean" else 0.0
    body = egg(offset, 0.03, -0.085, 0.475, 0.416, 0.561)
    d = np.minimum(body, egg(offset * 1.5, 0.145, 0.373, 0.328, 0.33, 0.315))
    d = np.minimum(d, egg(offset * 1.5, 0.085, 0.67, 0.167, 0.113, 0.086))
    for i in (-1, 1):
        d = np.minimum(
            d, egg(offset * 1.5 + i * 0.182, 0.389, 0.372, 0.095, 0.173, 0.097)
        )
        for j in (-1, 1):
            k = np.clip((-0.164 - y) / 0.364, 0, 1)
            a = x - i * (0.259 + 0.028 * k) - offset * (1 - k)
            b = z - j * (0.325 + 0.018 * k) + 0.07
            p = 4 if tag == "flat" else 2
            f = (
                abs(a / 0.121) ** p
                + abs(b / 0.148) ** p
                + abs((y + 0.164 + 0.364 * k) / 0.115) ** p
            ) ** (1 / p)
            d = np.minimum(d, (f - 1) * 0.12)
    d = gaussian_filter(d, 1.6)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    ver = sys.argv[1]
    assert (
        "/" + ("hermite/final" if ver == "hermite" else ver) + "/isolate/"
        in viewsculpt.__file__
    )
    for tag in sys.argv[2:]:
        ref = fixture(tag)
        inputs = pics(ref)
        vs = prepare(inputs, 192, aligned=True)
        print(tag, verify(ref, None), bilateral(vs), flush=True)
        try:
            print(detect(vs), flush=True)
        except ValueError as exc:
            print(exc)
        r = viewsculpt.reconstruct(inputs, aligned=True, fusion="clay", size=192)
        obj = Mesh.load(r.save(out / f"{ver}-{tag}.glb"))
        print(
            tag,
            verify(obj, None),
            r.report["initialization"],
            r.report["arches"].get("reason"),
            r.report["arches"]["selected"],
            review(obj, dict(samples(ref))),
            flush=True,
        )

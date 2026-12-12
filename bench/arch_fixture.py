"""Short tapered supports under an overhanging seat and a rounded body."""

import sys

import numpy as np
from arch_cases import folder
from pigment_cases import Mesh, names, photo, review, samples, verify
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt


def model(tag):
    p = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]

    def box(c, r, b):
        a = [abs(s - i) - j + b for s, i, j in zip((x, y, z), c, r, strict=True)]
        return (
            np.sqrt(sum(np.maximum(t, 0) ** 2 for t in a))
            + np.minimum(0, np.maximum(np.maximum(a[0], a[1]), a[2]))
            - b
        )

    if tag == "ottoman":
        d = box((0, 0.12, 0), (0.66, 0.21, 0.50), 0.08)
    else:
        d = (
            np.sqrt((x / 0.74) ** 2 + ((y - 0.04) / 0.39) ** 2 + (z / 0.43) ** 2) - 1
        ) * 0.4
    for i in [-1, 1]:
        for j in [-1, 1]:
            if tag == "ottoman":
                t = np.clip((0.01 - y) / 0.51, 0, 1)
                a = np.sqrt(
                    (x - i * (0.405 + 0.09 * t)) ** 2
                    + (z - j * (0.30 + 0.045 * t)) ** 2
                    + (y - 0.01 + 0.51 * t) ** 2
                ) - (0.131 - 0.036 * t)
            else:
                t = np.clip((-0.12 - y) / 0.34, 0, 1)
                a = np.sqrt(
                    (x - i * (0.394 + 0.036 * t)) ** 2
                    + ((z - j * (0.226 + 0.019 * t)) / 1.02) ** 2
                    + (y + 0.12 + 0.34 * t) ** 2
                ) - (0.157 - 0.023 * t)
            d = np.minimum(d, a)
    if tag in ("tortoise", "beam"):
        d = (
            np.sqrt(
                ((x - 0.02) / 0.465) ** 2
                + ((y - 0.02) / 0.445) ** 2
                + ((z + 0.03) / 0.648) ** 2
            )
            - 1
        ) * 0.44
        if tag == "tortoise":
            head = (
                np.sqrt(
                    (x / 0.98) ** 2
                    + ((y - 0.067) / 0.85) ** 2
                    + ((z - 0.586) / 1.22) ** 2
                )
                - 0.206
            )
            d = np.minimum(d, head)
        for i in [-1, 1]:
            for j in [-1, 1]:
                t = np.clip((-0.14 - y) / 0.412, 0, 1)
                ax = x - i * (0.222 + 0.04 * t)
                az = z - j * (0.359 + 0.084 * t) + 0.032
                a = np.sqrt((ax / 1.03) ** 2 + az**2 + (y + 0.14 + 0.412 * t) ** 2) - (
                    0.147 + 0.009 * j - 0.026 * t
                )
                d = np.minimum(d, a)
        if tag == "beam":
            d = np.minimum(d, box((0, -0.359, -0.03), (0.25, 0.032, 0.067), 0.022))
    if tag == "joined":
        d = np.minimum(d, box((0, -0.55, 0), (0.65, 0.065, 0.46), 0.036))
    d = gaussian_filter(d, 1.0)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


def pics(m):
    return {k: photo(*m.render(k, 192)) for k in names}


if __name__ == "__main__":
    ver = sys.argv[1]
    assert (
        "/" + ("hermite/final" if ver == "hermite" else ver) + "/isolate/"
        in viewsculpt.__file__
    )
    for tag in sys.argv[2:]:
        ref = model(tag)
        print(tag, verify(ref, None), flush=True)
        try:
            r = viewsculpt.reconstruct(pics(ref), aligned=True, fusion="clay", size=192)
            obj = Mesh.load(r.save(folder / f"{ver}-{tag}.glb"))
            print(tag, verify(obj, None), review(obj, dict(samples(ref))), flush=True)
        except ValueError as e:
            print(tag, str(e)[:220], flush=True)

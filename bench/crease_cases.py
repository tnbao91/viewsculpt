"""Independent fixtures for steps, bevels, grooves, a through hole and inclined faces."""

import sys

import numpy as np
from freeform import Mesh, inputs, review, root, samples, verify
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt
from audit import plot


def fixture(tag, slot_shift=0):
    p = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]

    def box(c, r, bevel=0.035):
        v = [abs(q - h) - s + bevel for q, h, s in zip((x, y, z), c, r, strict=True)]
        return (
            np.sqrt(sum(np.maximum(t, 0) ** 2 for t in v))
            + np.minimum(np.maximum(np.maximum(v[0], v[1]), v[2]), 0)
            - bevel
        )

    if tag == "steps":
        d = box((0, -0.46, 0), (0.74, 0.16, 0.47))
        for i, h in enumerate([0.22, 0.54, 0.92]):
            a = box(
                (0.41 * (i - 1), -0.34 + h / 2, -0.06), (0.221, h / 2, 0.40 - 0.07 * i)
            )
            d = np.minimum(d, a)
        d = np.maximum(d, 0.12 - np.sqrt((x - 0.41) ** 2 + (y - 0.34) ** 2))
        d = np.maximum(
            d, -box((0.11, -0.51, 0.45 + slot_shift / 96), (0.42, 0.044, 0.11), 0.016)
        )
    elif tag == "ramp":
        d = box((0, -0.43, 0), (0.65, 0.14, 0.46))
        a = np.maximum(
            box((0, 0.17, -0.19), (0.58, 0.52, 0.24)), (y - 0.36 + 0.52 * x) * 0.88
        )
        d = np.minimum(d, a)
        for i in [-0.4, 0.4]:
            rib = np.maximum(
                box((i, -0.02, 0.15), (0.085, 0.35, 0.26)), (y + 1.26 * z - 0.18) * 0.62
            )
            d = np.minimum(d, rib)
        d = np.maximum(d, -box((-0.22, 0.15, 0.0), (0.3, 0.066, 0.122), 0.023))
    else:
        raise ValueError(tag)
    d = gaussian_filter(d, 0.94)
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
    assert f"/{ver}/isolate/" in viewsculpt.__file__
    for tag in sys.argv[2:]:
        ref = fixture(tag)
        print(tag, verify(ref, None), flush=True)
        plot(
            "crease/" + tag + ".png", {"Ref": ref}, ["front", "left", "top", 37], False
        )
        vs = list(inputs(ref).values())
        try:
            result = viewsculpt.reconstruct(vs, aligned=True, size=192, fusion="clay")
            path = result.save(root / f"{ver}-{tag}.glb")
            m = Mesh.load(path)
            print(
                tag,
                result.report.get("envelope"),
                verify(m, None),
                review(m, dict(samples(ref))),
                flush=True,
            )
        except ValueError as exc:
            print(tag, exc, flush=True)

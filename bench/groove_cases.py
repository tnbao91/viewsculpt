"""Independent stepped panels with actual recesses and a projecting rib."""

import sys

import numpy as np
from freeform import Mesh, inputs, review, root, samples, verify
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import viewsculpt
from audit import plot

out = root.parent / "relief19"


def fixture(tag, depth=None):
    p = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]

    def box(c, r, b=0.024):
        a = [abs(s - i) - j + b for s, i, j in zip((x, y, z), c, r, strict=True)]
        return (
            np.sqrt(sum(np.maximum(t, 0) ** 2 for t in a))
            + np.minimum(0, np.maximum(np.maximum(a[0], a[1]), a[2]))
            - b
        )

    d = box((0, 0, 0), (0.675, 0.57, 0.31), 0.065)
    if tag in ("panel", "turned"):
        lower = 0.12 if depth is None else depth
        d = np.maximum(d, -box((0.04, -0.23, 0.31), (0.44, 0.065, lower), 0.018))
        d = np.minimum(d, box((-0.02, 0.20, 0.34), (0.40, 0.063, 0.066), 0.022))
        d = np.maximum(d, -box((-0.27, 0.04, -0.31), (0.05, 0.345, 0.08), 0.016))
        if tag == "turned":
            d = d.transpose(2, 0, 1)
    elif tag in ("blank", "paint"):
        d = np.minimum(d, box((-0.02, 0.20, 0.34), (0.40, 0.063, 0.066), 0.022))
    else:
        raise ValueError(tag)
    d = gaussian_filter(d, 0.85)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    v = v.astype(float) / 96 - 1
    a, b, c = v[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


def painted(ref):
    from PIL import Image
    from sweep_probe import names, photo

    imgs = {k: photo(*ref.render(k, 192)) for k in names}
    a = np.asarray(imgs["front"]).copy()
    a[111:124, 57:141, :3] = [138, 52, 32]
    a[111, 57:141, :3] = [72, 26, 16]
    a[123, 57:141, :3] = [235, 146, 92]
    imgs["front"] = Image.fromarray(a)
    return viewsculpt.prepare(imgs, 192, aligned=True)


if __name__ == "__main__":
    ver = sys.argv[1]
    assert f"/{ver}/isolate/" in viewsculpt.__file__
    for tag in sys.argv[2:]:
        ref = fixture(tag)
        print(tag, verify(ref, None), flush=True)
        if tag == "paint":
            import os

            vs = painted(ref)
            for v in vs:
                viewsculpt.predict(v, os.environ["VIEWSCULPT_MODEL"])
        else:
            vs = list(inputs(ref).values())
        try:
            result = viewsculpt.reconstruct(vs, aligned=True, size=192, fusion="clay")
            path = result.save(out / f"{ver}-{tag}.glb")
            m = Mesh.load(path)
            print(tag, verify(m, None), review(m, dict(samples(ref))), flush=True)
            plot(
                f"relief19/{ver}-{tag}.png",
                {"Ref": ref, ver: m},
                ["front", "back", "right", 37],
                True,
            )
        except ValueError as exc:
            print(tag, exc, flush=True)

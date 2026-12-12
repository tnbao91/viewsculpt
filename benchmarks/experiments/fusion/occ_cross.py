"""A new held-out shape with two overlapping arms that meet only at their base."""

import sys

import numpy as np
from body_build import verify
from filter_trial import review
from research_geometry import reconstruct
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from topo_probe import Mesh, names, photo, root
from transfer_review import samples

import viewsculpt
from audit import plot


def crossed():
    p = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]
    a = np.sqrt((x / 0.68) ** 2 + ((y + 0.54) / 0.32) ** 2 + (z / 0.5) ** 2) - 1
    for sign in (1, -1):
        t = np.clip((y + 0.5) / 1.18, 0, 1)
        center = sign * (0.41 - 0.9 * t)
        side = sign * (0.18 + 0.15 * t)
        arm = (
            np.sqrt(
                ((x - center) / 0.17) ** 2
                + ((z - side) / 0.12) ** 2
                + ((y + 0.5 - 1.18 * t) / 0.16) ** 2
            )
            - 1
        )
        a = np.minimum(a, arm)
    v, f, *_ = marching_cubes(gaussian_filter(a, 1.5), 0, allow_degenerate=False)
    v = v / 96 - 1
    i, j, k = v[f.T]
    if (i * np.cross(j, k)).sum() < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


out = root.parent / "occlusion/release"
if __name__ == "__main__":
    ref = crossed()
    if sys.argv[1] == "compare":
        print("ref", verify(ref, 2))
        refs = dict(samples(ref))
        models = {"Reference": ref}
        for ver in ["topology", "occlusion"]:
            path = out / f"{ver}-cross.glb"
            if not path.exists():
                continue
            mesh = Mesh.load(path)
            print(ver, verify(mesh, None), review(mesh, refs), flush=True)
            models[ver] = mesh
        plot("occlusion/release/cross.png", models, ["front", 37, 125], True)
    else:
        ver = sys.argv[1]
        assert f"/{ver}/isolate/" in viewsculpt.__file__
        images = {k: photo(*ref.render(k, 192)) for k in names}
        result = reconstruct(images, size=192, aligned=True, fusion="clay")
        print(
            result.save(out / f"{ver}-cross.glb"),
            result.report["comparison"],
            flush=True,
        )

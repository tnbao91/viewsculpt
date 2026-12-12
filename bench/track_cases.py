"""Further tests with bent stems and a rounded slab, after fitting straight branches."""

import sys

import numpy as np
import trimesh
from body_build import verify
from scipy import ndimage as nd
from skimage.measure import marching_cubes
from sweep_cases import Mesh, inputs, root, truth

dest = root.parent / "tracks/release"
dest.mkdir(exist_ok=True)
extra = ("bend", "slab", "sprout")


def shape(tag):
    if tag not in extra:
        return truth(tag)
    q = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = q[:, None, None], q[None, :, None], q[None, None, :]
    if tag == "slab":
        v = np.stack(
            np.broadcast_arrays(abs(x) - 0.55, abs(y + 0.61) - 0.13, abs(z) - 0.46)
        )
        field = np.sqrt((v.clip(min=0) ** 2).sum(0)) + np.minimum(0, v.max(0)) - 0.072
    else:
        field = (
            np.sqrt((x / 0.71) ** 2 + ((y + 0.56) / 0.27) ** 2 + (z / 0.57) ** 2) - 1
        ) * 0.31
    arms = [
        (-0.30, 0.17, 0.51, 0.38, 0.55, 0.128),
        (0.38, -0.17, -0.47, -0.27, 0.65, 0.143),
    ]
    if tag == "sprout":
        arms = [
            (-0.37, 0.24, -0.59, 0.39, 0.45, 0.103),
            (0.34, 0.1, 0.50, -0.34, 0.60, 0.116),
            (-0.13, -0.2, 0.02, -0.5, 0.72, 0.107),
        ]
    for i, (x0, z0, x1, z1, y1, r) in enumerate(arms):
        for t in np.linspace(0, 1, 80):
            offset = np.sin(t * np.pi) * (
                0.105 if tag == "bend" else 0.048 if tag == "sprout" else 0.0
            )
            cx = x0 + t * (x1 - x0) + offset * (-1) ** i
            cz = z0 + t * (z1 - z0) + offset
            cy = -0.55 + t * (y1 + 0.55)
            radius = r * (1 - 0.12 * t + 0.06 * np.sin(t * 6))
            box = tuple(
                slice(max(0, int((c + 0.8) * 96)), min(193, int((c + 1.2) * 96)))
                for c in (cx, cy, cz)
            )
            a, b, c = (q[s] for s in box)
            dist = (
                np.sqrt(
                    (a[:, None, None] - cx) ** 2
                    + (b[None, :, None] - cy) ** 2
                    + (c[None, None, :] - cz) ** 2
                )
                - radius
            )
            np.minimum(field[box], dist, out=field[box])
    smooth = nd.gaussian_filter(field, 1.3)
    smooth = np.copysign(np.maximum(abs(smooth), 1e-5), smooth)
    v, f, *_ = marching_cubes(smooth, 0, allow_degenerate=False)
    v = v / 96 - 1
    t = trimesh.Trimesh(v, f, process=False)
    if t.volume < 0:
        f = f[:, ::-1].copy()
    return Mesh(v, f)


if __name__ == "__main__":
    import viewsculpt

    version = sys.argv[1]
    assert f"/{version}/isolate/" in viewsculpt.__file__
    for tag in sys.argv[2:]:
        m = shape(tag)
        print(tag, verify(m, None), flush=True)
        vs = inputs(m)
        try:
            r = viewsculpt.reconstruct(
                list(vs.values()), aligned=True, size=192, fusion="clay"
            )
            print(
                r.save(dest / f"{version}-{tag}.glb"),
                r.report["comparison"],
                flush=True,
            )
        except ValueError as exc:
            print(tag, exc, flush=True)

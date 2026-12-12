"""Vary topology without changing dimensions. Test robustness of density fitting."""

from types import SimpleNamespace

import numpy as np
import trimesh
from vessel67_density import factory

from viewsculpt import Mesh, vessel
from viewsculpt.revolution import profile


def scene(depth, breaks):
    path = [
        (0, -70),
        (24, -70),
        (38, 70),
        (33, 70),
        (33 - depth * 0.1, 70 - depth),
        (0, 70 - depth),
    ]
    for i, fractions in zip([3, 1], breaks):
        p, q = np.array(path[i : i + 2])
        path[i + 1 : i + 1] = [p + t * (q - p) for t in fractions]
    obj = trimesh.creation.revolve(np.array(path), sections=104)
    x, y, z = obj.vertices.T
    m = Mesh(np.c_[x, z, -y] / 96, obj.faces)
    vs = []
    for name in ["front", "back", "left", "right", "top"]:
        z, g = m.render(name, 192)
        rgb = (57 + 160 * np.maximum(0, g @ [0.55, 0.44, 0.68]))[..., None] * [
            1,
            0.85,
            0.78,
        ]
        vs.append(
            SimpleNamespace(name=name, mask=np.isfinite(z), rgb=rgb.astype("uint8"))
        )
    return vs


if __name__ == "__main__":
    for key, breaks in [
        ("even", [[0.5], [0.5]]),
        ("thirds", [[1 / 3, 2 / 3]] * 2),
        ("near-rim", [[0.1], [0.9]]),
        ("inner", [[0.5], []]),
        ("edge", [[0.04, 0.96]] * 2),
    ]:
        for depth in [45, 123]:
            vs = scene(depth, breaks)
            options = []
            for k in [1, 2, 4, 8]:
                info = {}
                orig = vessel.lathe
                try:
                    vessel.lathe = factory(k)
                    vessel.fit(vs, vessel.frustum(profile(vs)[1]), info)
                finally:
                    vessel.lathe = orig
                options.append((info["fit"], k, info))
            fit, k, info = min(options)
            ok = (
                fit < 3
                and info["holdout"] < min(3, 0.85 * info["alt_error"])
                and info["light_z"] > 0
            )
            print(
                key,
                depth,
                k,
                info["depth"],
                round(fit, 2),
                round(info["holdout"], 2),
                ok,
                flush=True,
            )

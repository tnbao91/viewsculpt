"""Isolate mesh density effects. Use input image residuals to select tessellation."""

import general57_score as score
import numpy as np
import trimesh
from vessel67_blind import blind
from vessel67_cases import images, root, viewsculpt

from viewsculpt import Mesh, vessel
from viewsculpt.revolution import profile


def factory(count):
    def make(params, w, d, n, shift=0):
        low, high, b, a = params
        path = [(0, low), (b, low), (a, high)]
        if d:
            path.extend(
                [(a - w, high), (a - w - (a - b) * d / (high - low) + shift, high - d)]
            )
        path.append((0, high - d))
        for i in [3, 1] if d else [1]:
            path[i + 1 : i + 1] = np.linspace(path[i], path[i + 1], count + 1)[
                1:-1
            ].tolist()
        obj = trimesh.creation.revolve(np.array(path), sections=96)
        x, y, z = obj.vertices.T
        return Mesh(np.c_[x, z, -y] * (2 / n), obj.faces)

    return make


def test(t):
    vs = viewsculpt.prepare(images(t), 192, aligned=True)
    params = vessel.frustum(profile(vs)[1])
    options = []
    for count in [1, 2, 4, 8]:
        info = {}
        original = vessel.lathe
        try:
            vessel.lathe = factory(count)
            m = vessel.fit(vs, params, info)
        finally:
            vessel.lathe = original
        options.append((info["fit"], count, m, info))
        print(
            t,
            count,
            info["depth"],
            np.round([info["fit"], info["holdout"], info["alt_error"]], 3),
            flush=True,
        )
    _, count, m, info = min(options)
    print(t, "selected", count, info["depth"], flush=True)
    m.save(root / t / "density.glb")
    score.audit(t, "density")


if __name__ == "__main__":
    score.root = root
    for t in list(blind)[:4] + ["cup", "steep"]:
        test(t)

"""Frozen post-development cases: broad oblique base and one-sided details."""

import sys
import tempfile

import numpy as np
from arch_fixture import pics
from hidden_holdout import table
from hidden_score import Mesh, root

import viewsculpt
import viewsculpt.inner as module


def fixture(tag):
    a = table(False)
    v = a.vertices.copy()
    x, y, z = v.T
    f = np.clip((-y - 0.02) / 0.45, 0, 1)
    if tag == "wide":
        x *= 1.19
        z *= 0.92
        x += 0.041 * f
    elif tag == "bent":
        x += 0.029 * np.sin(f * np.pi) * np.sign(x)
        z -= 0.037 * f
        y *= 0.88
    elif tag == "ridge":
        u = np.abs(x) - 0.35
        w = np.abs(z) - 0.31
        t = np.exp(
            -(
                (y + 0.30) ** 2 / 0.003
                + (u + 0.084) ** 2 / 0.006
                + (w + 0.082) ** 2 / 0.006
            )
        )
        x -= 0.035 * np.sign(x) * t
        z -= 0.03 * np.sign(z) * t
    else:
        raise KeyError(tag)
    return Mesh(v, a.faces)


if __name__ == "__main__":
    stage = "local" if "/local/final/isolate/" in viewsculpt.__file__ else "inner"
    assert f"/{stage}/final/isolate/" in viewsculpt.__file__
    real = module.refine
    for tag in sys.argv[1:]:
        baseline = root.parent / stage if stage == "local" else root

        def capture(m, views):
            m.save(baseline / f"{tag}-0.glb")
            return real(m, views)

        module.refine = capture
        obj = fixture(tag)
        with tempfile.TemporaryDirectory() as cache:
            res = viewsculpt.reconstruct(
                pics(obj), aligned=True, size=192, fusion="clay", cache=cache
            )
        res.save(root.parent / stage / "release" / f"{tag}.glb")
        if "inner" not in res.report:
            res.mesh.save(baseline / f"{tag}-0.glb")
        print(tag, res.report.get("inner", "skipped"), flush=True)

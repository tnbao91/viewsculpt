"""Additional tests on a different support layout. Capture pre-correction mesh for paired evaluation."""

import sys
import tempfile

import numpy as np
from arch_fixture import pics
from hermite_cases import fixture
from hidden_score import Mesh, root

import viewsculpt
import viewsculpt.inner as module

folder = root.parent / "fair"


def new_shape(tag):
    obj = fixture("pig")
    v = obj.vertices.copy()
    x, y, z = v.T
    if tag == "ankle":
        f = np.exp(-(((y + 0.442) / 0.059) ** 2))
        x -= np.sign(x) * 0.038 * f * np.exp(-(((abs(x) - 0.18) / 0.11) ** 2))
        z -= (
            np.sign(z + 0.07)
            * 0.033
            * f
            * np.exp(-(((abs(z + 0.07) - 0.20) / 0.105) ** 2))
        )
    elif tag == "staggered":
        f = np.clip((-y - 0.15) / 0.4, 0, 1)
        x += 0.048 * f * np.sign(z + 0.07)
        z += 0.033 * f * np.sign(x)
    elif tag == "boot":
        f = np.exp(-(((y + 0.487) / 0.072) ** 2))
        x += 0.015 * f * np.sign(x)
        z -= (
            np.sign(z + 0.07)
            * 0.046
            * f
            * np.exp(-(((abs(z + 0.07) - 0.21) / 0.115) ** 2))
        )
        x *= 1.09
    else:
        raise KeyError(tag)
    return Mesh(v, obj.faces)


if __name__ == "__main__":
    assert "/local/final/isolate/" in viewsculpt.__file__
    real = module.refine
    for tag in sys.argv[1:]:

        def capture(m, views):
            m.save(folder / f"{tag}-0.glb")
            return real(m, views)

        module.refine = capture
        with tempfile.TemporaryDirectory() as cache:
            result = viewsculpt.reconstruct(
                pics(new_shape(tag)), aligned=True, size=192, fusion="clay", cache=cache
            )
        if "inner" not in result.report:
            result.mesh.save(folder / f"{tag}-0.glb")
        result.save(folder / f"{tag}-30.glb")
        print(tag, result.report.get("inner", "skipped"), flush=True)

"""Exercise the packaged solver end-to-end. Compare both revisions on its input."""

import importlib.util
import sys

import numpy as np
from meridian_cases import out, pics, shape, verify, viewsculpt

from viewsculpt import basin

spec = importlib.util.spec_from_file_location(
    "viewsculpt.basin35", out.parents[1] / "shell/final/isolate/viewsculpt/basin.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
solve = basin.solve


def capture(m, views):
    m.save(out.parent / f"{tag}-raw.glb")
    try:
        previous, info = old.checked(m, views)
    except ValueError as err:
        previous, info = m, dict(reason=str(err), selected=False)
    if tag == "curve":
        baseline = viewsculpt.Mesh.load(out / "curve-before.glb")
        np.testing.assert_array_equal(
            previous.vertices.astype("f"), baseline.vertices.astype("f")
        )
        np.testing.assert_array_equal(previous.faces, baseline.faces)
    else:
        viewsculpt.Result(
            previous, dict(basin=info, stage="audit.35 paired proposal")
        ).save(out / f"{tag}-before.glb")
    return solve(m, views)


if __name__ == "__main__":
    assert "/meridian/final/isolate/" in viewsculpt.__file__
    basin.solve = capture
    for tag in sys.argv[1:]:
        o = shape(tag)
        print(tag, verify(o, None), flush=True)
        res = viewsculpt.reconstruct(
            pics(o), aligned=True, size=192, fusion="clay", cache=out.parent / "cache"
        )
        res.save(out / f"{tag}.glb")
        print(tag, res.report["basin"], verify(res.mesh, None), flush=True)

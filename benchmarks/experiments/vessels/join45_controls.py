"""Validate complete reconstructions and compare with the previous stage."""

import numpy as np
from arch_fixture import pics
from fair_build import ref, root
from join45_case import Mesh, dst, out, tags

from viewsculpt import junction
from viewsculpt.images import prepare

for t in tags:
    a, b = Mesh.load(dst / f"{t}.glb"), Mesh.load(out / f"{t}-full.glb")
    np.testing.assert_array_equal(a.faces, b.faces)
    np.testing.assert_array_equal(a.vertices, b.vertices)
    print(t, "exact GLB match", flush=True)
for f in sorted((root.parent / "band/release").glob("*.glb")):
    try:
        junction.refine(Mesh.load(f), prepare(pics(ref(f.stem)), 192, aligned=True))
    except ValueError as exc:
        print(f.stem, "abstain", exc)
    else:
        raise AssertionError(f)

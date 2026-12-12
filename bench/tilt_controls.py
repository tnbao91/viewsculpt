"""Compare the isolated replay and exercise archived controls."""

import numpy as np
from fair_build import ref, root
from wall_case import Mesh, model, out, pics

from viewsculpt import imprint
from viewsculpt.images import prepare

dst = out.parent / "oblique43"
for tag in "ridge slant lean diagonal oval groove scoop bump".split():
    a, b = Mesh.load(dst / f"{tag}-full.glb"), Mesh.load(dst / f"release/{tag}.glb")
    for k in ["vertices", "faces"]:
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    print(tag, "matches reconstructed mesh")


def check(p, o):
    try:
        imprint.refine(Mesh.load(p), prepare(pics(o), 192, aligned=True))
    except ValueError as e:
        print(p.stem, "abstain", e, flush=True)
    else:
        raise AssertionError(p)


for tag in "cup turn back jug case short".split():
    check(out / f"release/{tag}.glb", model(tag))
for p in sorted((root.parent / "band/release").glob("*.glb")):
    check(p, ref(p.stem))

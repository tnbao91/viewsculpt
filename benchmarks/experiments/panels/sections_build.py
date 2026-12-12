"""Compare the new wheel using identical cached proposals, and check full reconstruction."""

import sys
import tempfile

import numpy as np
from arch_fixture import pics
from fair_build import Mesh, View, folder, inner, names, ref, source
from pigment_cases import images

import viewsculpt

stage = "band" if "/band/final/isolate/" in viewsculpt.__file__ else "sections"
assert f"/{stage}/final/isolate/" in viewsculpt.__file__
dst = folder.parent / stage / "release"

for tag in sys.argv[1:]:
    obj = ref(tag)
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    m = Mesh.load(source(tag))
    b, info = (inner.without_belly if tag == "staggered" else inner.refine)(m, vs)
    result = viewsculpt.Result(
        b, dict(inner=info, stage="final-stage replay", size=192, views=names)
    )
    if tag in ["spot", "staggered"]:
        with tempfile.TemporaryDirectory() as cache:
            data = images(obj, tag) if tag == "spot" else pics(obj)
            result = viewsculpt.reconstruct(
                data,
                aligned=True,
                size=192,
                fusion="clay",
                relative_color=tag == "spot",
                cache=cache if tag == "staggered" else None,
            )
        np.testing.assert_array_equal(
            result.mesh.vertices.astype("f"), b.vertices.astype("f")
        )
        np.testing.assert_array_equal(result.mesh.faces, b.faces)
    result.save(dst / f"{tag}.glb", unlit=tag == "spot")
    print(
        tag,
        info["moved"],
        info["depth_max"],
        info.get("independent_sections"),
        flush=True,
    )

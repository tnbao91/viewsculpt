"""Audit.31 end-to-end Spot; other cases replay the captured final-stage inputs."""

import sys

import numpy as np
from fair_cases import folder, new_shape
from hidden_review import Mesh, names, target
from hidden_score import root
from pigment_cases import images

import viewsculpt
from viewsculpt import inner
from viewsculpt.images import View

dst = folder / "release"
local = root.parent / "local"
fresh = ("ankle", "staggered", "boot")


def prior(tag):
    return folder / f"{tag}-30.glb" if tag in fresh else local / f"release/{tag}.glb"


def source(tag):
    return next(p for r in (folder, local, root) if (p := r / f"{tag}-0.glb").exists())


def ref(tag):
    return new_shape(tag) if tag in fresh else target(tag)


def build(tag):
    obj = ref(tag)
    a = Mesh.load(source(tag))
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    if tag in fresh:
        import json

        old = json.loads(prior(tag).with_suffix(".json").read_text())
        if "inner" not in old:
            viewsculpt.Result(
                a,
                dict(
                    inner=dict(selected=False, reason="No eligible profile"),
                    stage="unchanged",
                ),
            ).save(dst / f"{tag}.glb")
            return
    b, info = inner.refine(a, vs)
    res = viewsculpt.Result(
        b, dict(inner=info, stage="final-stage replay", size=192, views=names)
    )
    if tag == "spot":
        res = viewsculpt.reconstruct(
            images(obj, tag), aligned=True, size=192, fusion="clay", relative_color=True
        )
        np.testing.assert_array_equal(
            res.mesh.vertices.astype("f"), b.vertices.astype("f")
        )
        np.testing.assert_array_equal(res.mesh.faces, b.faces)
    res.save(dst / f"{tag}.glb", unlit=tag == "spot")
    print(tag, info["moved"], info["depth_max"], info["local_retries"], flush=True)


if __name__ == "__main__":
    assert "/fair/final/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        build(tag)

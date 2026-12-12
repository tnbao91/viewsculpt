"""Replay other loop meshes against the new postprocess."""

from tube_cases import Mesh, dest, pics, ref, tags, viewsculpt

from viewsculpt.grip import refine
from viewsculpt.images import prepare

assert "/grip/final/isolate/" in viewsculpt.__file__
for tag in tags:
    m = Mesh.load(dest / f"clay-{tag}.glb")
    try:
        refine(m, prepare(pics(ref(tag)), 192, aligned=True))
    except ValueError as exc:
        print(tag, "rejected", exc)
    else:
        raise AssertionError(tag)

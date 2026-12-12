from pigment_cases import images, out, shape

import viewsculpt

assert "chroma/final/isolate" in viewsculpt.__file__
for tag in ["spot", "orb", "panel", "stripe", "rib"]:
    print(tag, flush=True)
    result = viewsculpt.reconstruct(
        images(shape(tag), tag),
        size=192,
        aligned=True,
        fusion="clay",
        relative_color=True,
    )
    result.save(out.parent / "chroma" / f"{tag}-legacy.glb")

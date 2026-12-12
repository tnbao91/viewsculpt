"""Compare complete .41 runs against prior .40 runs using the same prediction cache."""

import sys

from wall_case import model, out, pics, viewsculpt

assert "/wall/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    result = viewsculpt.reconstruct(
        pics(model(tag)),
        size=192,
        aligned=True,
        fusion="clay",
        cache=out.parent / "grip/case",
    )
    result.save(out / f"{tag}-full.glb")
    print(tag, result.report.get("grip"), result.report.get("wall"), flush=True)

"""Reconstruct with the packaged version using cached input predictions."""

import sys

from tilt_case import angles, cases, model, out, pics, viewsculpt

assert "/oblique43/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    data = pics(tag, model(tag))
    res = viewsculpt.reconstruct(
        data,
        aligned=True,
        size=192,
        fusion="clay",
        cache=out / "cache"
        if tag in cases
        else out.parent / "inset/cache"
        if tag in angles
        else out.parent / "grip/case",
    )
    print(tag, res.report["imprint"], flush=True)
    res.save(out / f"{tag}-full.glb")

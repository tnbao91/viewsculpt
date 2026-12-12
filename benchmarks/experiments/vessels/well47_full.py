import sys

from well47_case import cache, model, out, pics, viewsculpt
from well47_predictions import install

install()
assert "/well47/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    hint = tag == "measured"
    if hint:
        tag = "high"
    result = viewsculpt.reconstruct(
        pics(model(tag)),
        aligned=True,
        size=192,
        fusion="clay",
        cache=cache(tag),
        cavity_fraction=0.236 if hint else None,
    )
    result.save(out / ("measured.glb" if hint else f"{tag}-full.glb"))
    print(tag, result.report.get("well"), flush=True)

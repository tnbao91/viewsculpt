import sys

from curve48_case import cache, model, out, pics, viewsculpt
from curve48_predictions import install
from patch46_predictions import install as earlier

earlier()
install()
assert "/curve48/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    result = viewsculpt.reconstruct(
        pics(model(tag)), aligned=True, size=192, fusion="clay", cache=cache(tag)
    )
    result.save(out / f"{tag}-full.glb")
    print(tag, result.report.get("curve"), flush=True)

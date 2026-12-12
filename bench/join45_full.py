import sys

from join45_case import cache, model, out, pics, viewsculpt

assert "/join45/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    result = viewsculpt.reconstruct(
        pics(model(tag)), aligned=True, size=192, fusion="clay", cache=cache(tag)
    )
    result.save(out / f"{tag}-full.glb")
    print(tag, result.report.get("junction"), flush=True)

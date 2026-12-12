from curve48_case import cache, model, out, pics, viewsculpt
from patch46_predictions import install

install()
assert "/well47/final/isolate/" in viewsculpt.__file__
result = viewsculpt.reconstruct(
    pics(model("reverse")),
    aligned=True,
    size=192,
    fusion="clay",
    cache=cache("reverse"),
)
result.save(out / "reverse.glb")
print(result.report["well"])

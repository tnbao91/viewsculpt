import sys

from edge49_batch import install
from edge49_case import images, out, viewsculpt

install()
assert "/edge49/final/isolate/" in viewsculpt.__file__
for t in sys.argv[1:]:
    print(t, flush=True)
    result = viewsculpt.reconstruct(images(t), size=192, fusion="clay", aligned=True)
    result.save(out / f"{t}-full.glb")
    print(t, result.report.get("contour"), flush=True)

import sys

from arch_fixture import pics
from freeform import Mesh, reference, review, samples, verify
from hermite_cases import out

import viewsculpt

version = sys.argv[1]
assert (
    f"/{version}/isolate/" in viewsculpt.__file__
    or f"/{version}/final/isolate/" in viewsculpt.__file__
)
for tag in sys.argv[2:]:
    ref = reference(tag)
    result = viewsculpt.reconstruct(pics(ref), size=192, fusion="clay", aligned=True)
    obj = Mesh.load(result.save(out / f"{version}-{tag}.glb"))
    print(tag, verify(obj, None), review(obj, dict(samples(ref))), flush=True)

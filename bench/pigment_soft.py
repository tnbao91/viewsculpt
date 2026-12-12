import sys

from pigment_cases import Mesh, out, review, samples, shape, verify
from pigment_stress import variations

import viewsculpt

ver = sys.argv[1]
assert "/" + ver + "/isolate/" in viewsculpt.__file__
for case in sys.argv[2:]:
    tag, mode = case.split("-")
    obj = shape(tag)
    views = next(v for name, v, _ in variations(tag) if name == mode)
    path = out / f"{ver}-{case}.glb"
    print(case, "start", flush=True)
    try:
        opt = {} if ver == "relief19" else dict(separate_paint=True)
        r = viewsculpt.reconstruct(
            views, aligned=True, size=192, fusion="clay", color=True, **opt
        )
        r.save(path)
        print(
            case,
            verify(Mesh.load(path), None),
            review(Mesh.load(path), dict(samples(obj))),
            flush=True,
        )
    except ValueError as e:
        print(case, e, flush=True)

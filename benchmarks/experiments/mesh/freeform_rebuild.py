import sys

from freeform import root
from topo_probe import inputs

import viewsculpt

assert "/relight/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    vs = inputs(tag)
    result = viewsculpt.reconstruct(vs, aligned=True, size=192, fusion="clay")
    p = result.save(root / f"relight-{tag}.glb")
    print(
        tag,
        result.report["comparison"],
        p.read_bytes() == (root / f"polished-{tag}.glb").read_bytes(),
        flush=True,
    )

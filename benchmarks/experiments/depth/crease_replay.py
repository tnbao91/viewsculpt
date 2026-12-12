import json
import sys

from crease_gate import load, out
from freeform import Mesh, review, samples, verify

import viewsculpt
from viewsculpt.envelope import rebuild

assert "/crease/isolate/" in viewsculpt.__file__
for t in sys.argv[1:]:
    ref, vs, old = load(t)
    obj, info = rebuild(old, vs)
    p = out / "release" / f"replay-{t}.glb"
    obj.save(p)
    p.with_suffix(".json").write_text(json.dumps(info, indent=2, allow_nan=False))
    m = Mesh.load(p)
    print(
        t, info["selected"], verify(m, None), review(m, dict(samples(ref))), flush=True
    )

import sys

import numpy as np
from freeform import review, verify
from hidden_protect import refine
from hidden_review import Mesh, distances, names, probes, root, samples, target

from viewsculpt.images import View

for tag in sys.argv[1:]:
    m = Mesh.load(root / f"{tag}-0.glb")
    obj = target(tag)
    ref = dict(samples(obj))
    views = [View(k, None, np.isfinite(ref[k][0])) for k in names]
    p, s = probes(obj)
    try:
        b, report = refine(m, views)
        path = root / "protected" / f"{tag}.glb"
        b.save(path)
        b = Mesh.load(path)
        print(tag, report["depth_max"], verify(b, None), flush=True)
        for label, mesh in [("base", m), ("protected", b)]:
            d = distances(mesh, p[~s])
            print(
                tag,
                label,
                d.mean().round(6),
                np.percentile(d, 95).round(6),
                review(mesh, ref)[:3].round(6),
                flush=True,
            )
    except ValueError as exc:
        print(tag, exc, flush=True)

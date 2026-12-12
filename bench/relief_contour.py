import json

import numpy as np
from body_build import verify
from edge_select import loss
from relief_patch import compose
from relief_probe import dest, inputs
from relief_score import aggregate, cub, measure, targets, truth
from relief_shell import contours, fit, photo_fit, seed

from audit import plot
from viewsculpt import Mesh

m, v, lighting = inputs(step="candidate")
d = dest / "side/cub"
ps = np.array(json.loads((d / "peaks.json").read_text())[:3])


def estimate(q, f):
    s = seed(q, f)
    return photo_fit(m, v, lighting, fit(m, s, s[3] * 0.08))


head = estimate(ps[:2].mean(0), 6)
cap = estimate(ps[2], 1.8)
head = contours(v, head)
print(head, flush=True)
models = {"Target": truth("cub"), "Prior": m}
refs = targets(models["Target"], cub)
for reach in [0, 0.6, 1.3]:
    try:
        out = compose(m, head, ps, [cap], margin=0.8, reach=reach)
        path = d / f"contour-{reach}.glb"
        out.save(path)
        out = Mesh.load(path)
        verify(out, 2)
        gain = loss(m, v, lighting) - loss(out, v, lighting)
        print(
            reach,
            gain.round(1),
            gain.sum().round(1),
            dict(aggregate(measure(out, refs))),
            flush=True,
        )
        models[str(reach)] = out
    except ValueError as e:
        print(reach, str(e)[:80])
plot("relief/contour.png", models, ["front", "left", "right", "top", -55, 120])

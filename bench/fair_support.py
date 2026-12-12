import sys

import numpy as np
from arch_fixture import model
from body_probe import grid
from fair_build import Mesh, View, inner, names, ref, source
from hidden_score import distances, probes, root
from scipy.ndimage import label

from viewsculpt.arches import detect, slices

for t in sys.argv[1:]:
    if t in ["staggered", "ankle", "boot", "ridge"]:
        obj = ref(t)
        m = Mesh.load(source(t))
    else:
        obj = model(t)
        m = Mesh.load(root.parent / f"arches/pigment-final-{t}.glb")
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    try:
        bot, top, r = detect(vs)
        tab, split = slices(m, vs, bot, top, r)
        residuals = np.array(
            [row[:, 4] for j, row in tab.items() if top + 2 < j < bot - 4]
        )
        body = grid(m, 192, top, bot)
        print(
            t,
            top,
            bot,
            r,
            split,
            np.percentile(residuals, [50, 90]),
            [label(a)[1] for a in body],
        )
        b, report = inner.refine(m, vs)
        p, s = probes(obj)
        print(
            t,
            report["centers"],
            *[distances(x, p[~s]).mean() for x in [m, b]],
            flush=True,
        )
    except ValueError as e:
        print(t, e)

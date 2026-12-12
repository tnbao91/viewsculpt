"""Test different falloffs on small silhouette dips; keep the broad-pad rule."""

import sys

import numpy as np
from fair_build import Mesh, View, inner, names, ref, source
from hidden_score import distances, probes
from inner_normals import interpolate

from viewsculpt.arches import runs

original = inner.protect_widths


def window(masks, top, bottom, r, y, reach, width, gain):
    gap_weights = original(masks, top, bottom, r, y)
    allrows = [
        [runs(masks[key][j]) for j in range(top, bottom + 1)]
        for key in ("front", "left")
    ]
    if any(len(a) != 2 for rows in allrows for a in rows):
        return gap_weights
    out = np.ones(len(y))
    for rows in allrows:
        g = np.array([a[1, 0] - a[0, 1] for a in rows])
        d = (
            np.minimum(np.maximum.accumulate(g), np.maximum.accumulate(g[::-1])[::-1])
            - g
        )
        for i in range(1, len(rows) - 1):
            if np.min(d[i - 1 : i + 2]) >= 2:
                out = np.minimum(
                    out, np.clip((abs(y - top - i) - r * reach) / (r * width), 0, 1)
                )
    return 1 - gain * (1 - out)


for t in sys.argv[1:]:
    obj = ref(t)
    m = Mesh.load(source(t))
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    p, s = probes(obj, 1729)
    p = p[~s]
    N = interpolate(obj, p)
    for params in [
        (0, 0.3, 0),
        (0.1, 0.35, 0.6),
        (0.2, 0.45, 1),
        (0.35, 0.5, 0.75),
        (0.55, 0.5, 1),
    ]:
        inner.protect_widths = lambda *a: window(*a, *params)
        b, _ = inner.refine(m, vs)
        d = distances(b, p)
        ang = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
        print(
            t,
            params,
            np.round(
                [d.mean(), np.percentile(d, 95), ang.mean(), np.percentile(ang, 95)], 4
            ),
            flush=True,
        )

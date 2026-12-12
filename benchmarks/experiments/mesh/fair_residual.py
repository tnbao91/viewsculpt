import sys

import numpy as np
from fair_probe import Mesh, View, baseline, inner, names, target

from viewsculpt.arches import runs, slices


def offsets(obj, vs):
    bottom, top, r = inner.detect(vs)
    data, split = slices(obj, vs, bottom, top, r)
    result = []
    for j in range(top, bottom - 4):
        a, b = [runs(v.mask[j]) for v in vs[:2]]
        if len(a) != 2 or len(b) != 2 or j not in data:
            continue
        est = data[j]
        actual = np.column_stack(
            [np.repeat(a.mean(1) - 0.5, 2), np.tile(b.mean(1) - 0.5, 2)]
        )
        sign = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        result.append(
            [j, *np.mean((actual - est[:, :2]) * sign, axis=0), np.median(est[:, 4])]
        )
    return np.array(result)


for tag in sys.argv[1:]:
    obj = target(tag)
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    m = Mesh.load(baseline(tag))
    o = offsets(m, vs)
    print(tag, o[0, 0], np.median(o[:, 3]).round(3))
    for val in o[:, 1:3].T:
        print(" ".join(f"{a:.1f}" for a in val))

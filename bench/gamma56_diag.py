import sys

import numpy as np
from gamma56_eval import inputs, prepare, root

from viewsculpt.shadow_depth import bounds


def diagnostic(v):
    a, b, c, d = bounds(v.mask)
    g = v.rgb.mean(2)
    mid = (c + d) // 2
    row = np.median(g[mid - 13 : mid + 13, a:b], axis=0)
    pair = np.stack([row[:10], row[::-1][:10]])
    flat = np.median(row[10:17])
    lo = row.min()
    errors = []
    for power in (1, 2.2):
        u = (pair**power - lo**power) / (flat**power - lo**power)
        slope2 = u.max() ** 2 - 1
        x, y = u
        res = ((x + y) / 2) ** 2 + ((x - y) / 2) ** 2 / slope2 - 1
        errors.append(res)
    mask = (np.min(pair, axis=0) > lo + 3) & (np.min(pair, axis=0) < flat - 3)
    e = np.array(errors)[:, mask]
    return e


if __name__ == "__main__":
    for i in range(80):
        vals = []
        for mode in ["1", "srgb"]:
            v = prepare(
                inputs(root.parent / "gamma56" / sys.argv[1] / str(i), mode),
                192,
                aligned=True,
            )[0]
            e = diagnostic(v)
            vals.append(np.round(np.mean(abs(e), axis=1), 4))
            if i in [8, 55]:
                print(i, mode, np.round(e, 3))
        print(i, *vals)

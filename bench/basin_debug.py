import sys

import numpy as np
from basin_fresh import Mesh, basin, fixture, out, pics

from viewsculpt.images import prepare

for tag in sys.argv[1:]:
    m = Mesh.load(out / f"{tag}-before.glb")
    o = fixture(tag)
    vs = prepare(pics(o), 192, aligned=True)
    try:
        b, info = basin.recover(m, vs)
    except ValueError as e:
        print(tag, e)
        continue
    print(tag, info)
    for name in ("top", "bottom", "front", "left", "back", "right"):
        gt, a, c = [x.render(name, 192)[0] for x in (o, m, b)]
        mask = np.isfinite(a) & np.isfinite(c)
        truth = mask & np.isfinite(gt)
        err = abs(a[mask] - c[mask])
        print(
            name,
            "before/after",
            np.round(
                [abs(a[truth] - gt[truth]).mean(), abs(c[truth] - gt[truth]).mean()], 4
            ),
            "delta",
            round(err.max(), 4),
            (err > 0.05).sum(),
        )

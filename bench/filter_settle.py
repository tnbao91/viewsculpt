"""Move only the surrounding surface while locking previously accepted relief."""

import numpy as np
from body_mirror import ramp
from curve_build import paths
from inverse import optimize
from lod_repair import fix
from part_fit import shape
from scipy.spatial import cKDTree


def settle(obj, views, rows, initial, parts, reach=13, steps=22, lock=1.2):
    v = obj.vertices * 96

    def distance(curves):
        return np.min(
            [cKDTree(p).query(v)[0] - r for p, r in paths(curves, 192)], axis=0
        )

    near = distance(rows)
    w = ramp((reach - near) / (reach * 0.44)) * ramp((near - 0.1) / lock)
    if initial:
        w *= ramp((distance(initial) - 0.15) / 1.1)
    for q in parts:
        c, Q = shape(q[:7], q[7], 192)
        u = v - c
        d = np.sqrt(((u @ np.linalg.inv(Q)) * u).sum(1))
        w *= ramp((d - 1.05) * 4)
    refined = optimize(
        obj,
        views,
        steps=steps,
        rate=0.12,
        tether=0.06,
        pooled=True,
        mobility=w,
        grazing=True,
    )
    return fix(refined)[0]


if __name__ == "__main__":
    import json

    from body_build import verify
    from curve_validate import validate_images
    from edge_select import loss
    from filter_join import stats
    from filter_probe import root as dest
    from lamp import policy
    from relief_probe import inputs, root

    from viewsculpt import Mesh

    m, v, light = inputs("otter", "drift", "candidate")
    data = json.loads((dest / "seeds.json").read_text())
    parts = json.loads(
        (root / "drift/otter/auto/features/parts/parts.json").read_text()
    )
    ps = parts["parts"] + parts["secondary"]
    rows = data["accepted"] + [json.loads((dest / "retry.json").read_text())[0]]
    obj = Mesh.load(dest / "both-0.2.glb")
    with policy(True):
        for r in (10, 16, 24):
            out = settle(obj, v, rows, data["initial"], ps, reach=r)
            path = dest / f"settled-{r}.glb"
            out.save(path)
            new = Mesh.load(path)
            verify(new, 2)
            gains = validate_images(m, new, rows, v)
            print(
                "result",
                r,
                stats(new),
                (loss(m, v, light) - loss(new, v, light)).round(1),
                gains.sum(1).round(1),
                flush=True,
            )

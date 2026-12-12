"""Diagnostic only. Supply the true crops to isolate fitting from detection."""

import numpy as np
from caps52_run import dst, extra, images, truth
from edge49_review import save
from PIL import Image

from viewsculpt import Mesh, prepare
from viewsculpt.cap_profile import solve
from viewsculpt.sweep import illumination

rows = []
for t in extra + ["surface", "flush", "raised"]:
    m = Mesh.load(dst / f"{t}-before.glb")
    vs = prepare(images(t), 192, aligned=True)
    light = illumination(m, vs)[2]
    g = vs[0].rgb.mean(2)
    z = truth(t).render("front", 192)[0]
    prev = m.render("front", 192)[0]
    if t in extra:
        boxes = [(i, 7, 10, 14) for i in [-35, -3, 29]]
        floor = 22 if t == "deck" else 12
    elif t == "surface":
        boxes = [(i, 8, 6, 12) for i in [-39, -9, 21]]
        floor = 25
    else:
        boxes = [
            (-42, 15, 10, 12),
            (-9, 15, 10, 10),
            (18, 15, 9, 11),
            (-26, -11, 11, 8),
            (8, -11, 12, 8),
        ]
        floor = 23 if t == "flush" else 17
    y, x = np.indices(z.shape)
    for i, (u, v, w, h) in enumerate(boxes):
        if t == "raised":
            h = w
        cx, cy = 96 + u, 96 - v
        region = (abs(x + 0.5 - cx) < w + 6) & (abs(y + 0.5 - cy) < h + 6)
        flat = region & (abs(z - floor) < 0.15)
        cap = (abs(x + 0.5 - cx) < 2) & (abs(y + 0.5 - cy) < 2)
        ref = np.median(z[cap]) - floor
        old = np.median(prev[cap]) - np.median(prev[flat])
        params, cost, _ = solve(g, [cx - w, cx + w, cy - h, cy + h], light)
        span = params[cost < cost.min() + 0.3, 1]
        estimate = span.min() + 0.4 * min(1, np.ptp(span))
        rows.append(
            dict(
                tag=t,
                index=i,
                reference=ref,
                mesh=old,
                estimate=estimate,
                cost=cost.min(),
                low=span.min(),
                high=span.max(),
            )
        )
    vals = np.array(
        [
            [r[k] for k in ["reference", "mesh", "estimate", "cost"]]
            for r in rows
            if r["tag"] == t
        ]
    )
    print(t, vals.round(2), flush=True)
save(dst / "oracle.csv", rows)
for t in ["short", "tall"]:
    print(
        t,
        {
            k: np.count_nonzero(
                np.any(
                    np.array(Image.open(f)) != np.array(Image.open(images("loft")[k])),
                    axis=2,
                )
            )
            for k, f in images(t).items()
        },
    )

"""Score the projected through-hole area at the ground truth profile view."""

import csv

import numpy as np
from curve48_case import Mesh, dst, model, setup, tags
from scipy import ndimage as nd


def holes(m, angle):
    fg = np.isfinite(m.render(angle, 384)[0])
    return nd.binary_fill_holes(fg) & ~fg


rows = []
for t in tags:
    a = -setup(t)[2]
    gt, b, c = [
        holes(o, a)
        for o in [
            model(t),
            Mesh.load(dst / f"{t}-before.glb"),
            Mesh.load(dst / f"{t}.glb"),
        ]
    ]
    print(t, "area", gt.sum(), b.sum(), c.sum(), "XOR", (gt ^ b).sum(), (gt ^ c).sum())
    if t == "tab":
        assert not gt.any() and not c.any()
    else:
        assert c.any()
    rows.append(
        dict(
            tag=t,
            yaw=a,
            target=gt.sum(),
            before=b.sum(),
            after=c.sum(),
            error_before=(gt ^ b).sum(),
            error_after=(gt ^ c).sum(),
        )
    )
with (dst / "gap.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

import json

import numpy as np
from edge_select import loss
from lamp_data import truth
from relief_patch import compose
from relief_probe import dest, inputs
from relief_score import board
from scipy import ndimage as nd

from audit import plot

for mode in ["world", "drift"]:
    m, v, lighting = inputs("hare", mode, "candidate")
    data = json.loads((dest / "verified" / mode / "hare/decision.json").read_text())[
        "attempts"
    ][0]
    head = np.array(data["shell"])
    ps = np.array(data["parts"])
    new = compose(m, head, ps, [], margin=0.8, reach=0.6)
    gt = truth("hare")
    print(mode)
    for mesh in [gt, m, new]:
        print(loss(mesh, v, lighting).round(2))
        d, p = mesh.render("front", 192)
        diff = abs(
            v[0].rgb.mean(2)
            - np.maximum(*[p @ g[:3] + g[3] for g in lighting["front"]])
        )
        labels, n = nd.label((diff > 14) & v[0].mask & np.isfinite(d), np.ones((3, 3)))
        print(
            [
                (
                    int((labels == i).sum()),
                    np.round(nd.center_of_mass(labels == i), 1).tolist(),
                )
                for i in np.argsort(np.bincount(labels.ravel()))[:-6:-1]
                if i
            ]
        )
    models = {"Target": gt, "Prior": m, "Rejected": new}
    plot(f"relief/{mode}-reject.png", models, ["front", "left", "right", -45, 135])
    board(models, dest / (mode + "-reject-crop.png"), (0, 12, 33))

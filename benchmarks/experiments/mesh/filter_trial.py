"""One-variable filter sweep on reopened geometry."""

import json

import numpy as np
from body_build import verify
from edge_select import loss
from filter_normal import deform
from filter_probe import root
from lamp_data import truth
from relief_probe import dest, inputs
from relief_score import board
from transfer_review import names, samples

from viewsculpt import Mesh
from viewsculpt.metrics import score


def review(m, refs):
    rows = [score(refs[k], v) for k, v in samples(m) if k not in names]
    return np.array(
        [
            np.mean([r[k] for r in rows])
            for k in ["iou", "depth_mae", "normal_deg", "detail_corr", "detail_mae"]
        ]
    )


def run():
    m, views, light = inputs("otter", "drift", "candidate")
    h = np.array(
        json.loads((dest / "final/drift/otter/decision.json").read_text())["attempts"][
            0
        ]["shell"]
    )
    gt = truth("otter")
    refs = dict(samples(gt))
    prev = loss(m, views, light)
    print("base", review(m, refs).round(5), prev.round(1), flush=True)
    objects = {"Target": gt, "Prior": m}
    for label, args in [
        ("soft", {}),
        ("strong", dict(steps=12, angle=0.45, tether=0.015)),
        ("narrow", dict(steps=8, angle=0.18, tether=0.02)),
        ("region", dict(support=h, steps=10, angle=0.36, tether=0.025)),
        ("support", dict(support=h, bias=0.75, tether=0.012)),
        ("full", dict(support=h, bias=1.0, tether=0.004)),
    ]:
        out = deform(m, **args)
        path = root / (label + ".glb")
        out.save(path)
        obj = Mesh.load(path)
        try:
            verify(obj, 2)
        except ValueError as e:
            print(e, flush=True)
            continue
        print(
            label,
            review(obj, refs).round(5),
            (prev - loss(obj, views, light)).round(1),
            flush=True,
        )
        objects[label] = obj
    board(objects, root / "trial.png", (-5, 33, 44), (0, 38, -55))


if __name__ == "__main__":
    run()

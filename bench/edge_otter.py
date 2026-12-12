import numpy as np
from body_eval import evaluate
from curve_polish import log
from part_metrics import regions
from signal_audit import target
from transfer_shapes import dest

from audit import plot
from viewsculpt import Mesh

if __name__ == "__main__":
    gt = target()[0]
    eye = regions(gt)["eyes"]
    models = {
        "Prior": Mesh.load(dest.parent / "body/verified/body.glb"),
        "Edge": Mesh.load(dest / "otter/body/body.glb"),
        "Exposure": Mesh.load(dest / "verified/otter-exposure/candidate.glb"),
        "Light only": Mesh.load(dest / "verified/otter/candidate.glb"),
    }
    with (dest / "verified/otter-exposure/compare.csv").open("w") as f:
        writer = None
        for name, m in models.items():
            writer = log(name, m, gt, eye, writer, f)
            rows = evaluate(m, gt)
            print(
                name,
                [
                    (k, round(np.mean([r[k] for r in rows]), 5))
                    for k in [
                        "body_iou",
                        "body_depth",
                        "depth_mae",
                        "body_angle",
                        "over20",
                        "worst_iou",
                    ]
                ],
            )
    plot(
        "transfer/verified/otter-exposure/compare.png",
        {"Target": gt, **models},
        ["front", 55, 125, -55],
    )
    plot(
        "transfer/verified/otter-exposure/face.png",
        {
            k: Mesh((m.vertices - [-0.06, 0.375, 0]) * 1.67, m.faces)
            for k, m in {"Target": gt, **models}.items()
        },
        ["front", 37, -40],
    )

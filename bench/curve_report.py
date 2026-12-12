"""Score the released trial GLBs, including candidates rejected in previous rounds."""

import numpy as np
from curve_polish import log
from curve_trial import dest, src
from part_metrics import regions
from signal_audit import target

from audit import plot
from viewsculpt import Mesh


def run():
    gt = target()[0]
    eye = regions(gt)["eyes"]
    models = {
        "Previous": src,
        "Two pairs": Mesh.load(dest / "cli/reduced.glb"),
        "Full": Mesh.load(dest / "verified/full.glb"),
        "New 80k": Mesh.load(dest / "verified/reduced.glb"),
    }
    with (dest / "scores.csv").open("w") as file:
        w = None
        for key, m in models.items():
            w = log(key, m, gt, eye, w, file)
    items = {"Reference": gt, "Previous": src, "New 80k": models["New 80k"]}
    plot(
        "lines/compare.png",
        {
            k: Mesh((o.vertices - np.array([-0.065, 0.33, 0])) * 1.78, o.faces)
            for k, o in items.items()
        },
        ["front", 37, -40],
    )
    plot("lines/body.png", items, [-18, 52, 125])


if __name__ == "__main__":
    run()

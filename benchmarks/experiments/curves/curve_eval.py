import json

import numpy as np
from curve_build import build, paths
from curve_trial import dest, src
from fusion_report import summarize
from lod_repair import issues, validate
from relight import test
from signal_audit import target

from audit import plot
from viewsculpt import Mesh


def measure(m, gt):
    result = summarize(m, gt)
    print(
        "global",
        *[round(result[k], 4) for k in ["iou", "normal_deg", "depth_mae"]],
        flush=True,
    )
    stats = [test(m, a) for a in ["front", 37, -40, 52, -52, 18, -18]]
    for k in ["line_corr", "lines_mae", "normal"]:
        print(k, np.round([s[k] for s in stats], 3), flush=True)


def run(file="trial"):
    rows = json.loads((dest / (file + ".json")).read_text())
    gt = target()[0]
    models = {"Reference": gt, "Previous": src}
    measure(src, gt)
    for offset in [0.0, 0.2, -0.2]:
        lines = paths(rows, 192)
        name = f"{file}-{offset}"
        path = dest / f"{name}.glb"
        m = build(src, lines, 192, offset)
        m.save(path)
        m = Mesh.load(path)
        print(name, len(m.faces), issues(m)[1], flush=True)
        try:
            validate(m, 2)
        except ValueError as e:
            print(e, flush=True)
        measure(m, gt)
        models[name] = m
        plot(
            "lines/" + file + ".png",
            {
                k: Mesh((o.vertices - np.array([-0.065, 0.33, 0])) * 1.79, o.faces)
                for k, o in models.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])

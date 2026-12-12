import csv
import json

import numpy as np
from curve_build import build, paths
from curve_smooth import smooth
from curve_trial import ROOT, dest, src
from fusion_report import summarize
from lod_repair import decimate, fix, issues, validate
from part_metrics import regions
from relight import test
from scipy import ndimage as nd
from signal_audit import region, target

from audit import plot
from viewsculpt import Mesh

angles = ["front", 37, -40, 52, -52, 18, -18, 63, -63]


def evaluate(m, gt, eye):
    stats = summarize(m, gt)
    rows = []
    for a in angles:
        mask, (z, n), _ = region(384, a)
        d, p = m.render(a, 384)
        perf = test(m, a)
        valid = np.isfinite(z) & np.isfinite(d)
        err = np.rad2deg(np.arccos(np.clip((n * p).sum(2), -1, 1)))
        rim = valid & ~mask & nd.binary_dilation(mask, iterations=6)
        eyes = valid & np.isclose(eye.render(a, 384)[0], z, atol=1e-4, rtol=0)
        body = valid & (np.arange(len(z))[:, None] > 192)
        rows.append(
            dict(
                angle=a,
                **stats,
                **{
                    k: perf[k]
                    for k in [
                        "line_corr",
                        "normal",
                        "lines_mae",
                        "overall_mae",
                        "pixels",
                        "covered",
                    ]
                },
                rim=err[rim].mean(),
                eye=err[eyes].mean(),
                body=err[body].mean(),
            )
        )
    return rows


def log(name, m, gt, eye, writer, file):
    validate(m, 2)
    if issues(m)[0].size:
        raise ValueError(name)
    rows = evaluate(m, gt, eye)
    for stats in rows:
        row = dict(method=name, faces=len(m.faces), **stats)
        if writer is None:
            writer = csv.DictWriter(file, fieldnames=row)
            writer.writeheader()
        writer.writerow(row)
    file.flush()
    print(
        name,
        *[
            round(np.mean([r[k] for r in rows]), 4)
            for k in [
                "iou",
                "normal_deg",
                "line_corr",
                "normal",
                "lines_mae",
                "rim",
                "eye",
                "body",
            ]
        ],
        flush=True,
    )
    return writer


def run(mode="smooth"):
    gt = target()[0]
    eye = regions(gt)["eyes"]
    params = json.loads((ROOT / "audit/parts/cli/parts.json").read_text())
    lines = paths(json.loads((dest / "search.json").read_text()), 192)
    models = {"Reference": gt, "Previous": src}
    with (dest / (mode + ".csv")).open("w") as file:
        w = log("previous", src, gt, eye, None, file)
        for steps in [0, 4, 12, 28] if mode == "smooth" else [0.65, 1.3, 2.6]:
            base = smooth(src, params["parts"], 192, steps if mode == "smooth" else 4)
            full = build(base, lines, 192, 0.2, 0 if mode == "smooth" else steps)
            m = fix(decimate(full, 80000))[0]
            name = f"{mode}-{steps}"
            path = dest / (name + ".glb")
            m.save(path)
            m = Mesh.load(path)
            log(name, m, gt, eye, w, file)
            models[name] = m
            plot(f"lines/{mode}-full.png", models, [-18, 52, 125])
            plot(
                f"lines/{mode}-face.png",
                {
                    k: Mesh((o.vertices - np.array([-0.065, 0.33, 0])) * 1.78, o.faces)
                    for k, o in models.items()
                },
                ["front", 37, -40],
            )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])

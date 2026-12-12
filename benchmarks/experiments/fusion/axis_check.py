"""Change only the support axes in weighted-direct. Compare both outer spans."""

import csv
import os

import numpy as np
from fusion_report import summarize
from model_audit import OUT, N, inputs
from profile_audit import sections
from research_maps import predict
from select_mesh import rank
from weighted_audit import dest, load_views, topology, weighted

from audit import plot
from viewsculpt import Mesh


def spans(obj, mask):
    z = obj.render("front", N)[0] + obj.render("back", N)[0][:, ::-1]
    values = [[], []]
    for y, runs in sections(mask[::-1].T):
        if len(runs) < 3:
            continue
        for k, x in enumerate([runs[0], runs[-1]]):
            if len(x) >= 4:
                d = z[N - 1 - y, x]
                if np.isfinite(d).any():
                    values[k].append(float(d.max() / len(x)))
    return {
        k: float(np.median(a)) if a else None
        for k, a in zip(["image_left", "image_right"], values)
    }


def run(tag):
    if tag == "knight":
        truth, views = load_views(tag)
    else:
        truth = Mesh.load(
            dest / "figure-truth.glb" if tag == "figure" else OUT / tag / "truth.glb"
        )
        views = inputs(truth)[:3]
        for v in views:
            predict(v, os.environ["VIEWSCULPT_MODEL"])
    folder = dest / "profiles"
    models = {"Target": truth} if truth else {}
    weighted(views, "direct", observed_only=True).save(folder / f"{tag}-observed.glb")
    with (folder / f"{tag}-axes.csv").open("w") as file:
        writer = None
        for mode in ["legacy", "weighted", "observed", "round"]:
            obj = Mesh.load(folder / f"{tag}-{mode}.glb")
            models[mode] = obj
            row = dict(
                asset=tag,
                method=mode,
                **topology(obj),
                **spans(obj, views[0].mask),
                **rank(views, obj),
            )
            if truth:
                row.update(summarize(obj, truth))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(
                tag,
                mode,
                [
                    round(float(row[k]), 3)
                    for k in ["image_left", "image_right", "loss", "iou", "depth_mae"]
                    if row.get(k) is not None
                ],
                flush=True,
            )
    plot(
        f"weighted/profiles/{tag}-axes.png",
        models,
        [37, 125, "front", "top"],
        bool(truth),
    )


if __name__ == "__main__":
    for tag in ["knight", "figure", "otter"]:
        run(tag)

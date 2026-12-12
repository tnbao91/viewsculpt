"""Audit selected vessel sections, false positive controls and aggregate errors."""

import csv

import numpy as np
from body_build import verify
from filter_trial import review
from lamp import policy
from model_audit import DIR, OUT, inputs, names
from transfer_review import samples
from warp_batch import cases, out, source
from warp_build import read
from warp_carve import process
from warp_controls import check

from audit import plot
from viewsculpt import Mesh, prepare


def verify_all():
    dest = out.parent
    for case in cases:
        base, src, _, _ = source(case)
        info = read(src / "run.json")["lighting"]
        folder = dest / "regular" / case
        obj = Mesh.load(folder / read(folder / "decision.json")["selected"])
        with policy(info["separate"], info.get("world_axis")):
            check(
                case,
                obj,
                prepare({k: base / (k + ".png") for k in names}, 192, aligned=True),
            )
    for tag in ["panel", "bowl", "pot", "loop", "seal"]:
        folder = dest / "objects" / tag / "regular"
        gt = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        check(
            tag,
            Mesh.load(folder / read(folder / "decision.json")["selected"]),
            inputs(gt),
        )
    rows = list(csv.DictReader((dest / "scores.csv").open()))
    for method in ["Prior", "Warp"]:
        values = np.array(
            [
                [float(r[k]) for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                for r in rows
                if r["method"] == method and r["group"] == "novel"
            ]
        )
        print(method, values.shape, values.mean(0))
        if method == "Prior":
            old = values
        else:
            print("better", ((values - old) * [1, -1, -1, 1] > 0).sum(0))
    for tag in ["mug", "tall", "wide"]:
        build = dest / ("new-mug" if tag == "mug" else "final-" + tag)
        folder = dest / "objects" / tag
        gt = Mesh.load(folder / "truth.glb")
        run = read(build / "run.json")
        prior = next(
            x
            for x in run["options"]
            if x["accepted"] and not x["path"].startswith("cavity/")
        )
        path = build / prior["path"]
        v = prepare({k: folder / (k + ".png") for k in names}, 192, aligned=True)
        light = run.get("lighting", {})
        with policy(light.get("separate", False), light.get("world_axis")):
            from pathlib import Path
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as temp:
                trial = process(path, v, Path(temp) / "retest", run["source_euler"])
                replay = build / "candidate.glb"
                assert trial.read_bytes() == replay.read_bytes()
        models = {"Target": gt, "Prior": Mesh.load(path), "Final": Mesh.load(replay)}
        refs = dict(samples(gt))
        for k, m in models.items():
            z = m.render("top", 192)[0]
            idx = (95, 81) if tag == "mug" else (91, 101)
            print(
                tag,
                k,
                round(np.max(z[np.isfinite(z)]) - z[idx], 2),
                verify(m, 0 if tag == "mug" else 2),
                review(m, refs).round(5),
                flush=True,
            )
        plot(f"warp/{build.name}/masks.png", models, [*names, 37, -45], errors=True)


if __name__ == "__main__":
    verify_all()

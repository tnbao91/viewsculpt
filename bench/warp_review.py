"""Inspect reopened estimates against targets excluded from fitting."""

import csv

import numpy as np
from body_build import verify
from filter_join import stats
from lamp_data import names, truth
from relief_score import board
from transfer_review import samples
from warp_batch import cases, out, source
from warp_build import read

from audit import plot
from viewsculpt import Mesh
from viewsculpt.metrics import score

out = out.parent / "regular"


def load(case):
    base, _, _, path = source(case)
    gt = (
        Mesh.load(base / "truth.glb")
        if case.startswith("fresh/")
        else truth(case.split("/")[1])
    )
    prior = Mesh.load(path)
    folder = out / case
    chosen = read(folder / "decision.json")["selected"]
    new = Mesh.load(folder / chosen) if chosen else prior
    verify(new, verify(prior, None)["euler"])
    return {"Target": gt, "Prior": prior, "Warp" if chosen else "Retained": new}


def save(rows, name):
    with (out.parent / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    total = []
    for case in cases:
        models = load(case)
        plot(
            f"warp/regular/{case}/masks.png",
            models,
            ["front", "left", "back", "right", "top", 37, -45],
            errors=True,
        )
        refs = dict(samples(models["Target"]))
        summary = []
        for method, m in list(models.items())[1:]:
            results = []
            for k, obs in samples(m):
                row = score(refs[k], obs)
                total.append(
                    dict(
                        case=case,
                        method=method,
                        angle=k,
                        group="input" if k in names else "novel",
                        **row,
                    )
                )
                if k not in names:
                    results.append(row)
            summary.append(
                [
                    np.mean([r[k] for r in results])
                    for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]
                ]
            )
        print(case, np.array(summary).round(5).tolist(), flush=True)
        if case == "drift/otter":
            board(models, out.parent / "face.png", (-5, 31, 44), (0, 38, -55))
            for k, m in list(models.items())[1:]:
                print(k, stats(m))
    save(total, "scores.csv")

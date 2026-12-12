"""Recompute selection from measured inputs, compare to independently verified GLBs."""

import csv
import os

import numpy as np
from fusion_report import read
from model_audit import DIR, OUT, inputs, tags
from research_maps import predict
from try_fusion import choose

from viewsculpt import Mesh


def run():
    summary = read(DIR / "summary.csv")
    with (DIR / "policy.csv").open("w") as f:
        writer = None
        for tag in tags:
            truth = Mesh.load(
                DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
            )
            front = inputs(truth)[0]
            predict(front, os.environ["VIEWSCULPT_MODEL"])
            candidates = read(DIR / f"{tag}-selection.csv")
            topology = read(DIR / "oblique" / f"{tag}.csv")
            reports = {
                r["method"]: dict(
                    loss=float(r["loss"]),
                    watertight=next(
                        t["watertight"] == "True"
                        for t in topology
                        if t["method"] == r["method"]
                    ),
                )
                for r in candidates
            }
            result = choose(front, reports)
            stats = next(
                r
                for r in summary
                if r["asset"] == tag and r["method"] == result["selected"]
            )
            row = dict(**result, **stats)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    for group in [
        [r for r in summary if r["label"] == "Current"],
        read(DIR / "policy.csv"),
    ]:
        print(
            np.round(
                [
                    np.mean([float(r[k]) for r in group])
                    for k in [
                        "iou",
                        "depth_mae",
                        "normal_deg",
                        "detail_corr",
                        "worst_iou",
                        "front_detail",
                        "front_angle",
                    ]
                ],
                4,
            )
        )


if __name__ == "__main__":
    run()

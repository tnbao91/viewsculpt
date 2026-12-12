"""Measure MoGe outputs directly, before any shape reconstruction."""

import csv
import os

import numpy as np
from fixtures import OUT, ROOT, photo
from research_maps import predict
from scipy.ndimage import binary_erosion

from viewsculpt import Mesh, prepare

DIR = ROOT / "audit/fusion"
DIR.mkdir(exist_ok=True, parents=True)
N = 192
names = ["front", "left", "back", "right", "top"]
tags = ["otter", "bowl", "loop", "panel", "seal", "pot"]


def inputs(truth):
    return prepare(
        {name: photo(*truth.render(name, N)) for name in names}, N, aligned=True
    )


def run():
    with (DIR / "model.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "asset",
                "camera",
                "normal_deg",
                "depth_median_centered_mae",
                "oracle_affine_mae",
                "oracle_scale",
            ]
        )
        for tag in tags:
            truth = Mesh.load(
                DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
            )
            for v in inputs(truth):
                predict(v, os.environ["VIEWSCULPT_MODEL"])
                z, p = truth.render(v.name, N)
                m = binary_erosion(v.mask, iterations=2)
                x = v.depth[m].astype(float)
                y = z[m]
                deg = np.degrees(
                    np.arccos(np.clip((p[m] * v.normal[m]).sum(1), -1, 1))
                ).mean()
                a, b = np.polyfit(x, y, 1)
                row = [
                    tag,
                    v.name,
                    deg,
                    np.abs(x - y - np.median(x - y)).mean(),
                    np.abs(x * a + b - y).mean(),
                    a,
                ]
                writer.writerow(row)
                file.flush()
                print(tag, v.name, np.round(row[2:], 2), flush=True)


if __name__ == "__main__":
    run()

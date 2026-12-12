"""Rank candidates using only the provided observations. Never inspect test views."""

import csv
import os
import sys

import numpy as np
from model_audit import DIR, OUT, N, inputs, tags
from research_maps import predict
from scipy import ndimage as nd

from viewsculpt import Mesh
from viewsculpt.refine import basis


def rank(views, obj):
    rows = []
    for v in views:
        z, p = obj.render(v.name, N)
        seen = np.isfinite(z)
        mask = nd.binary_erosion(v.mask & seen, iterations=2)
        if mask.sum() < 10:
            raise ValueError(f"Insufficient overlap in {v.name}")
        iou = (seen & v.mask).sum() / (seen | v.mask).sum()
        norm = np.arccos(np.clip((v.normal[mask] * p[mask]).sum(1), -1, 1))
        y = v.rgb[mask].mean(1)
        A = basis(p)[mask]
        coefficients = np.linalg.lstsq(A, y, rcond=None)[0]
        residual = np.mean(np.abs(A @ coefficients - y)) / 255
        rows.append([1 - iou, np.mean(norm), residual])
    miss, angle, shade = np.mean(rows, axis=0)
    return dict(
        miss=miss, normal_rad=angle, shading=shade, loss=4 * miss + angle + 2 * shade
    )


def run(tag):
    ref = Mesh.load(DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb")
    views = inputs(ref)
    for v in views:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    rows = []
    for method in ["legacy", "direct", "guard", "support"]:
        obj = Mesh.load(DIR / f"{tag}-{method}.glb")
        rows.append(dict(asset=tag, method=method, **rank(views, obj)))
    rows.sort(key=lambda x: x["loss"])
    with (DIR / f"{tag}-selection.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(tag, [(row["method"], round(row["loss"], 4)) for row in rows], flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)

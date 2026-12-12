"""Probe whether retaining the old frontal surface helps. Does not use evaluation views to construct."""

import csv
import os
import sys

import numpy as np
from fusion_probe import fit
from model_audit import DIR, OUT, N, inputs, tags
from oblique_audit import angles, renders
from research_maps import predict
from scipy import ndimage as nd
from select_mesh import rank
from skimage.measure import marching_cubes

from viewsculpt import Mesh
from viewsculpt.metrics import score
from viewsculpt.refine import refine
from viewsculpt.volume import lifted, signed


def hybrid(views, prior, method):
    field = np.full((N, N, N), 3, dtype="f")
    for v in views:
        np.minimum(field, lifted(signed(v.mask), v.R), out=field)
    hull = field > 0
    for v in views:
        cap, z = fit(v, hull, method)
        if v.name == "front":
            depth, _ = prior.render("front", N)
            old = lifted(depth, v.R)
            cap = np.where(np.isfinite(old), old, cap).astype("f")
        np.minimum(field, cap - z, out=field)
    pts, f, *_ = marching_cubes(
        nd.gaussian_filter(np.maximum(field, -3), 0.84), 0, allow_degenerate=False
    )
    pts = pts.astype(float) - (N - 1) / 2
    a, b, c = pts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    pts, _ = refine(pts, f, views, 4, 1.0)
    return Mesh(pts * 2 / N, f)


def run(tag):
    folder = DIR / "front"
    folder.mkdir(exist_ok=True)
    truth = Mesh.load(
        DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
    )
    views = inputs(truth)
    for v in views:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    with (DIR / f"{tag}-selection.csv").open() as file:
        rows = list(csv.DictReader(file))
    parent = next(r["method"] for r in rows if r["method"] != "legacy")
    legacy = Mesh.load(DIR / f"{tag}-legacy.glb")
    obj = hybrid(views, legacy, parent)
    path = folder / f"{tag}.glb"
    obj.save(path)
    obj = Mesh.load(path)

    def allviews(m):
        yield from renders(m)
        for yaw in [37, 65, 125, 155, -135, -45, "front"]:
            yield m.render(yaw, N)

    with (folder / f"{tag}.csv").open("w") as f:
        writer = None
        values = []
        for ang, a, b in zip(
            angles + [37, 65, 125, 155, -135, -45, "front"],
            allviews(truth),
            allviews(obj),
        ):
            row = dict(asset=tag, method=parent, angle=ang, **score(a, b))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            values.append(
                [row[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
            )
        print(
            tag,
            parent,
            np.round(np.mean(values[:-1], 0), 4),
            np.round(values[-1], 3),
            rank(views, obj)["loss"],
            flush=True,
        )


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)

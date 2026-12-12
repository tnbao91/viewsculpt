"""Projective signed distance fusion with uncertainty and a silhouette bound."""

import csv
import os
import sys

import numpy as np
import trimesh
from examples import knight_sheet
from fusion_probe import fit, fuse
from fusion_report import read, summarize
from model_audit import DIR, OUT, N, inputs, tags
from research_geometry import reconstruct
from research_maps import predict
from scipy import ndimage as nd
from select_mesh import rank
from skimage.measure import marching_cubes

from audit import plot
from viewsculpt import Mesh, prepare
from viewsculpt.refine import refine
from viewsculpt.volume import lifted, signed

dest = DIR.parent / "weighted"
dest.mkdir(exist_ok=True)


def observed_axes(view, views):
    # Each support maximum needs a perpendicular silhouette on the omitted axis.
    optical = {int(np.argmax(abs(v.R[2]))) for v in views}
    plane = [i for i in range(3) if i != int(np.argmax(abs(view.R[2])))]
    return tuple(j for j, i in enumerate(plane) if i in optical)


def weighted(
    views,
    method,
    *,
    observed_only=False,
    lateral=False,
    top_mask=False,
    projection=None,
    surface_report=None,
):
    field = np.full((N,) * 3, 3, dtype="f")
    for v in views:
        np.minimum(field, lifted(signed(v.mask), v.R), out=field)
    inside = field > 0
    calibration = inside
    if projection:
        calibration = np.ones_like(inside)
        for view in views:
            if view.name not in ("top", "bottom"):
                calibration &= lifted(view.mask, view.R)
    total = np.zeros_like(field)
    weights = np.zeros_like(field)
    limit = np.full_like(field, 3)
    for v in views:
        if projection and v.name not in projection:
            continue
        if top_mask and v.name in ("top", "bottom"):
            continue
        support_views = (
            [q for q in views if q.name not in ("top", "bottom")] if lateral else views
        )
        axes = observed_axes(v, support_views) if observed_only or lateral else (0, 1)
        cap, z = fit(v, calibration, method, support_axes=axes)
        gap = cap - z
        conf = lifted(np.clip(v.normal[:, :, 2], 0, 1).astype("f"), v.R)
        rim = lifted(
            np.minimum(1, nd.distance_transform_edt(v.mask) / 4).astype("f"), v.R
        )
        # Surface-facing cameras with reliable foreground take precedence.
        # Suppress observations far behind first hit. Bound free space separately.
        d = gap * np.maximum(0.25, conf)
        w = (0.05 + conf * conf) * rim * np.clip((9 - d) / 6, 0, 1)
        total += w * np.clip(d, -5, 5)
        weights += w
        np.minimum(limit, gap + 2 + (1 - conf) * 5, out=limit)
    blended = total / np.maximum(weights, 0.001)
    field = np.minimum(field, np.minimum(limit, np.where(weights > 0.001, blended, 3)))
    pts, f, *_ = marching_cubes(
        nd.gaussian_filter(np.clip(field, -3, 3), 0.92), 0, allow_degenerate=False
    )
    pts = pts.astype(float) - (N - 1) / 2
    a, b, c = pts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    original = pts
    pts, _ = refine(pts, f, views, 4, 1.0)
    if surface_report is not None:
        from viewsculpt.surface import guard

        positions, surface_report["surface"] = guard(original * 2 / N, pts * 2 / N, f)
        return Mesh(positions, f)
    return Mesh(pts * 2 / N, f)


def load_views(tag):
    if tag == "knight":
        truth = None
        views = prepare(knight_sheet(), N, aligned=True)
    else:
        truth = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        views = inputs(truth)
    for v in views:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    return truth, views


def topology(obj):
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    comps = trimesh.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(len(tm.faces)), min_len=1
    )
    return dict(
        watertight=bool(tm.is_watertight), components=len(comps), euler=tm.euler_number
    )


def run(tag):
    truth, views = load_views(tag)
    objects = {}
    if truth:
        objects["Target"] = truth
        policy = next(
            r["selected"] for r in read(DIR / "policy.csv") if r["asset"] == tag
        )
        objects["policy"] = Mesh.load(DIR / f"{tag}-{policy}.glb")
    else:
        objects["legacy"] = reconstruct(views, size=N, model=None, aligned=True).mesh
        objects["guard"] = fuse(views, "guard")
    for method in ["support", "direct", "guard"]:
        objects["weighted-" + method] = weighted(views, method)
    with (dest / f"{tag}.csv").open("w") as file:
        writer = None
        for name, obj in objects.items():
            if name == "Target":
                continue
            path = dest / f"{tag}-{name}.glb"
            obj.save(path)
            obj = Mesh.load(path)
            row = dict(asset=tag, method=name, **topology(obj), **rank(views, obj))
            if truth:
                row.update(summarize(obj, truth))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(
                tag,
                name,
                row["components"],
                row["euler"],
                np.round(
                    [
                        row[k]
                        for k in [
                            "miss",
                            "loss",
                            "iou",
                            "depth_mae",
                            "normal_deg",
                            "front_detail",
                        ]
                        if k in row
                    ],
                    4,
                ),
                flush=True,
            )
    plot(f"weighted/{tag}.png", objects, [37, 125, -45, "front"], bool(truth))


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["knight", *tags]:
        run(tag)

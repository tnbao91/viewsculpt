"""Three-view counterexample. Distinguish observed scanline bounds from inferred ones."""

import csv
import os
import sys

import numpy as np
from fusion_probe import fit
from fusion_report import summarize
from model_audit import OUT, N, inputs
from research_geometry import reconstruct
from research_maps import predict
from scipy import ndimage as nd
from select_mesh import rank
from skimage.measure import marching_cubes
from weighted_audit import dest, load_views, topology, weighted

from audit import plot
from viewsculpt import Mesh
from viewsculpt.refine import refine
from viewsculpt.volume import lifted, signed


def sections(hit):
    for y in np.flatnonzero(hit.any(0)):
        xs = np.flatnonzero(hit[:, y])
        yield y, np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1)


def construct(views, mode):
    field = np.full((N,) * 3, 3, dtype="f")
    for v in views:
        np.minimum(field, lifted(signed(v.mask), v.R), out=field)
    hull = field > 0
    caps = {
        v.name: fit(v, hull, "direct", support_axes=(0 if v.name != "left" else 1,))
        for v in views
    }
    hit = hull.any(2)
    front = caps["front"][0][..., 0]
    back = caps["back"][0][..., 0]
    if mode != "axis":
        hi = (N / 2) - np.argmax(hull[:, :, ::-1], axis=2)
        lo = np.argmax(hull, axis=2) - (N / 2)
        correction = np.zeros((*front.shape, 2))
        for y, runs in sections(hit):
            for x in runs:
                a = front[x, y]
                b = back[x, y]
                half = (hi[x, y] - lo[x, y]) * 0.5
                mid = (hi[x, y] + lo[x, y]) * 0.5
                rad = np.minimum(len(x) * 0.56, half)
                t = (x - x.mean()) / (0.5 * len(x))
                curvature = np.sqrt(np.maximum(0, 1 - t * t))
                center = mid + np.clip(
                    np.median((a - b) / 2 - mid), rad - half, half - rad
                )
                target = rad * curvature
                weight = np.clip((0.24 * N - len(x)) / (0.14 * N), 0, 1)
                if mode == "bound":
                    weight *= np.clip(1.8 * (half - rad) / np.maximum(half, 1), 0, 1)
                for k, (value, sign) in enumerate([(a, 1), (b, -1)]):
                    trend = nd.gaussian_filter1d(value, max(1, len(x) / 6))
                    correction[x, y, k] = weight * (sign * center + target - trend)
        front += nd.gaussian_filter(correction[:, :, 0], (0.5, 1.2))
        back += nd.gaussian_filter(correction[:, :, 1], (0.5, 1.2))
    for name, (cap, z) in caps.items():
        if name == "left" and mode != "axis":
            continue
        np.minimum(field, cap - z, out=field)
    pts, f, *_ = marching_cubes(
        nd.gaussian_filter(np.clip(field, -3, 3), 0.86), 0, allow_degenerate=False
    )
    pts = pts.astype(float) - (N - 1) / 2
    a, b, c = pts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    pts, _ = refine(pts, f, views, 4, 1.0)
    return Mesh(pts * 2 / N, f)


def thickness(obj, mask):
    front = obj.render("front", N)[0]
    back = obj.render("back", N)[0][:, ::-1]
    spans = []
    for y, runs in sections(mask[::-1].T):
        if len(runs) < 3:
            continue
        for run in (runs[0], runs[-1]):
            if len(run) < 4:
                continue
            depth = (front + back)[N - 1 - y, run]
            if np.isfinite(depth).any():
                spans.append(float(depth.max() / len(run)))
    return float(np.median(spans)) if spans else None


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
    models = {"Target": truth} if truth else {}
    folder = dest / "profiles"
    folder.mkdir(exist_ok=True)
    with (folder / f"{tag}.csv").open("w") as file:
        writer = None
        for mode in ["legacy", "weighted", "axis", "bound", "round"]:
            if mode == "legacy":
                obj = reconstruct(views, model=None, size=N, aligned=True).mesh
            elif mode == "weighted":
                obj = weighted(views, "direct")
            else:
                obj = construct(views, mode)
            path = folder / f"{tag}-{mode}.glb"
            obj.save(path)
            obj = Mesh.load(path)
            models[mode] = obj
            row = dict(
                asset=tag,
                method=mode,
                **topology(obj),
                **rank(views, obj),
                ratio=thickness(obj, views[0].mask),
            )
            if truth:
                row.update(summarize(obj, truth))
                row["target_ratio"] = thickness(truth, views[0].mask)
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(
                tag,
                mode,
                row["components"],
                [
                    round(row[k], 3)
                    for k in [
                        "ratio",
                        "target_ratio",
                        "miss",
                        "loss",
                        "iou",
                        "depth_mae",
                        "normal_deg",
                    ]
                    if row.get(k) is not None
                ],
                flush=True,
            )
    plot(f"weighted/profiles/{tag}.png", models, [37, 125, "front", "top"], bool(truth))


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["knight", "figure", "otter"]:
        run(tag)

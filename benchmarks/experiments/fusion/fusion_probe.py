"""Candidate reconstructions. Only RGB-derived maps and masks enter fuse()."""

import csv
import os
import sys

import numpy as np
from fixtures import OUT
from model_audit import DIR, N, inputs, tags
from research_geometry import reconstruct
from research_maps import predict
from scipy import ndimage as nd
from scipy.optimize import least_squares
from skimage.measure import marching_cubes

from viewsculpt import Mesh
from viewsculpt.metrics import score
from viewsculpt.refine import refine
from viewsculpt.volume import integrate, lifted, signed


def fit(v, hull, method, *, support_axes=(0, 1)):
    i = np.argmax(abs(v.R[2]))
    sign = int(v.R[2, i])
    hit = hull.any(i)
    high = (N - 1) / 2 - np.argmax(np.flip(hull, i) if sign > 0 else hull, i)
    low = -(N - 1) / 2 + np.argmax(hull if sign > 0 else np.flip(hull, i), i)

    def screen(x):
        return lifted(x, v.R).squeeze(axis=i)

    depth = v.depth.astype(float)
    depth -= np.median(depth[v.mask])
    if method not in ("raw", "direct"):
        depth = integrate(v.mask, depth, v.normal, 10 / N)
    pred = screen(depth)
    # Orthogonal silhouettes give the maximum depth per scanline along both axes.
    pairs = []
    for j in support_axes:
        valid = hit.sum(j) > 5
        a = np.where(hit, pred, -np.inf).max(j)[valid]
        b = np.where(hit, high, -np.inf).max(j)[valid]
        if len(a) and np.ptp(b) > 1:
            pairs.append((a, b))

    def residual(x):
        return np.r_[
            np.concatenate([a * x[0] + x[1] - b for a, b in pairs]),
            np.full(20, 10 * (x[0] - 1)),
        ]

    offset = np.median(high[hit] - pred[hit])
    if pairs:
        scale, offset = least_squares(
            residual,
            [1, offset],
            loss="soft_l1",
            f_scale=2,
            bounds=([0.45, -N], [2, N]),
        ).x
    else:
        scale = 1.0
        offset = np.percentile(high[hit] - pred[hit], 5)
    cap = pred * scale + offset
    if method in ("support", "guard", "direct"):
        # Match measured maxima only near support contacts. Diffuse residuals
        # locally so separate parts at the same height can move independently.
        for _ in range(3):
            rhs = np.zeros_like(cap)
            weight = np.zeros_like(cap)
            for j in support_axes:
                peak = np.where(hit, cap, -N).max(j, keepdims=True)
                target = np.where(hit, high, -N).max(j, keepdims=True)
                active = hit & (high >= target - 1)
                strength = np.where(active, np.exp(np.minimum(0, (cap - peak) / 4)), 0)
                rhs += strength * np.clip(target + 0.4 - peak, -12, 12)
                weight += strength
            blur = N * 0.036
            cap += nd.gaussian_filter(rhs, blur) / (
                nd.gaussian_filter(weight, blur) + 0.04
            )
        if method == "guard":
            # Allow more space near occlusion boundaries.
            conf = np.clip((screen(v.normal[:, :, 2]) - 0.12) / 0.65, 0, 1)
            cap += (1 - conf) * N * 0.035
            cap = np.maximum(cap, low + 0.14 * (high - low))
    if method == "soft":
        confidence = np.clip((screen(v.normal[:, :, 2]) - 0.1) / 0.65, 0, 1)
        cap += (1 - confidence) * 0.035 * N
    cap = np.clip(cap, low, high + 0.5)
    return np.expand_dims(cap.astype("f"), i), np.arange(N, dtype="f").reshape(
        [N if k == i else 1 for k in range(3)]
    ) * sign - sign * (N - 1) / 2


def fuse(views, method):
    field = np.full((N, N, N), 3, dtype="f")
    for v in views:
        np.minimum(field, lifted(signed(v.mask), v.R), out=field)
    hull = field > 0
    for v in views:
        cap, z = fit(v, hull, method)
        np.minimum(field, cap - z, out=field)
    pts, f, *_ = marching_cubes(
        nd.gaussian_filter(np.maximum(field, -3), 0.92), 0, allow_degenerate=False
    )
    pts = pts.astype(float) - (N - 1) / 2
    a, b, c = pts[f.T]
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    pts, _ = refine(pts, f, views, 4, 1.0)
    return Mesh(pts * 2 / N, f)


def run(tag):
    truth = Mesh.load(
        DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
    )
    views = inputs(truth)
    for v in views:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    angles = [
        37,
        65,
        125,
        155,
        -135,
        -45,
        "front",
        "left",
        "back",
        "right",
        "top",
        "bottom",
    ]
    refs = [truth.render(a, N) for a in angles]
    with (DIR / (tag + ".csv")).open("w") as file:
        writer = None
        for method in [
            "legacy",
            "raw",
            "poisson",
            "soft",
            "support",
            "guard",
            "direct",
        ]:
            path = DIR / f"{tag}-{method}.glb"
            mesh = (
                Mesh.load(path)
                if os.getenv("REUSE_PROBE") and path.exists()
                else (
                    reconstruct(views, size=N, model=None, aligned=True).mesh
                    if method == "legacy"
                    else fuse(views, method)
                )
            )
            if not (os.getenv("REUSE_PROBE") and path.exists()):
                mesh.save(path)
            mesh = Mesh.load(path)
            rows = []
            for a, ref in zip(angles, refs):
                row = dict(
                    asset=tag, method=method, angle=a, **score(ref, mesh.render(a, N))
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                rows.append(
                    [row[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                )
            print(tag, method, np.round(np.mean(rows[:6], 0), 4), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)

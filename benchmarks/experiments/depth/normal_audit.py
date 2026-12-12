"""Fit edge tangents to visible camera normals while anchoring vertex positions."""

import csv
import os
import sys

import numpy as np
from model_audit import DIR, OUT, N, inputs, tags
from oblique_audit import angles, renders
from research_maps import predict
from scipy.sparse import coo_matrix

from viewsculpt import Mesh
from viewsculpt.images import unit
from viewsculpt.mesh import normals, render
from viewsculpt.metrics import score
from viewsculpt.refine import lookup


def fit_normals(obj, views):
    v = obj.vertices * N / 2
    f = obj.faces
    n = normals(v, f)
    total = 0.3 * n
    for view in views:
        z, _ = render(v, f, view.R, N, n)
        cam = v @ view.R.T
        uv = [(N - 1) / 2 - cam[:, 1], (N - 1) / 2 + cam[:, 0]]
        gap = np.abs(lookup(np.where(np.isfinite(z), z, -N), uv) - cam[:, 2])
        pred = np.stack(
            [lookup(channel, uv) for channel in view.normal.transpose(2, 0, 1)], 1
        )
        weight = np.clip(1 - gap / 1.6, 0, 1) * np.clip(n @ view.R[2], 0, 1) ** 2
        weight *= lookup(view.mask.astype(float), uv) * np.clip(pred[:, 2], 0, 1)
        total += weight[:, None] * (pred @ view.R)
    target = unit(total)
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    edges = v[a] - v[b]
    length = np.maximum(0.15, np.linalg.norm(edges, axis=1))
    # Scalar displacement along each vertex normal. Solve graph Laplacian by Jacobi.
    shift = np.sum(edges * (target[a] + target[b]), 1) * 0.5
    weights = 1 / length
    mat = coo_matrix((weights, (a, b)), shape=(len(v), len(v))).tocsr()
    mat += mat.T
    source = np.bincount(b, weights * shift, minlength=len(v)) - np.bincount(
        a, weights * shift, minlength=len(v)
    )
    degree = mat.sum(1).A1
    d = np.zeros(len(v))
    for _ in range(32):
        d = 0.2 * d + 0.8 * (source + mat @ d) / (degree + 0.13)

    def cross(x):
        i, j, k = x[f.T]
        return np.cross(j - i, k - i)

    orig = cross(v)
    for _ in range(20):
        final = v + n * d[:, None]
        bad = np.sum(orig * cross(final), axis=1) < 0.1 * np.sum(orig**2, axis=1)
        if not bad.any():
            return Mesh(final * 2 / N, f)
        d[np.unique(f[bad])] *= 0.5
    raise ValueError("Inverted triangles")


def run(tag):
    folder = DIR / "normals"
    folder.mkdir(exist_ok=True)
    with (DIR / f"{tag}-selection.csv").open() as file:
        parent = next(csv.DictReader(file))["method"]
    obj = Mesh.load(DIR / f"{tag}-{parent}.glb")
    truth = Mesh.load(
        DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
    )
    views = inputs(truth)
    for v in views:
        predict(v, os.environ["VIEWSCULPT_MODEL"])

    def allviews(m):
        yield from renders(m)
        for yaw in [37, 65, 125, 155, -135, -45, "front"]:
            yield m.render(yaw, N)

    refs = list(allviews(truth))
    with (folder / f"{tag}.csv").open("w") as f:
        writer = None
        for i in range(1, 4):
            obj = fit_normals(obj, views)
            if i == 2:
                obj.save(folder / f"{tag}.glb")
            values = []
            for ang, a, b in zip(
                angles + [37, 65, 125, 155, -135, -45, "front"], refs, allviews(obj)
            ):
                row = dict(asset=tag, method=parent, step=i, angle=ang, **score(a, b))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                values.append(
                    [row[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                )
            print(
                tag,
                i,
                np.round(np.mean(values[:-1], 0), 4),
                np.round(values[-1], 3),
                flush=True,
            )


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)

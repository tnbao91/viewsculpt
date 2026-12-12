"""Locate residuals on the final mesh by whether the correction could reach them."""

import csv

import igl
import numpy as np
from band_unseen import model
from fair_build import Mesh, ref, root, source
from hidden_score import probes
from inner_normals import interpolate

dst = root.parent / "band"
rows = []
for tag in ["wide", "ridge", "staggered", "boot", "cabinet"]:
    fresh = tag == "cabinet"
    obj = model(tag) if fresh else ref(tag)
    m = Mesh.load(dst / "unseen/cabinet-input.glb" if fresh else source(tag))
    b = Mesh.load(dst / ("unseen" if fresh else "release") / f"{tag}.glb")
    assert np.array_equal(m.faces, b.faces)
    changed = np.linalg.norm(m.vertices - b.vertices, axis=1) > 1.0e-7
    p, s = probes(obj, 72451, 120000)
    p = p[~s]
    sq, idx, q = igl.point_mesh_squared_distance(p, b.vertices, b.faces)
    error = np.sqrt(sq) * 96
    theta = np.degrees(
        np.arccos(np.clip((interpolate(obj, p) * interpolate(b, p)).sum(1), -1, 1))
    )
    count = changed[b.faces[idx]].sum(1)
    for region, mask in [
        ("fixed", count == 0),
        ("border", (count > 0) & (count < 3)),
        ("moved", count == 3),
    ]:
        rows.append(
            dict(
                tag=tag,
                region=region,
                samples=mask.sum(),
                mean_px=error[mask].mean(),
                mean_angle=theta[mask].mean(),
                over_1px=(error[mask] > 1).sum(),
                over_30deg=(theta[mask] > 30).sum(),
            )
        )
        print(
            tag,
            region,
            mask.sum(),
            round(error[mask].mean(), 3),
            round(theta[mask].mean(), 2),
            (error[mask] > 1).sum(),
            (theta[mask] > 30).sum(),
        )
with (dst / "release/regions.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

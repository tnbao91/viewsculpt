"""Measure normals on corresponding mesh edges crossing the old patch boundary."""

import csv

import igl
import numpy as np
from join45_case import dst, model

from viewsculpt.images import unit
from viewsculpt.mesh import Mesh, normals


def angle(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def evaluate(tag):
    gt = model(tag)
    old = Mesh.load(dst / f"{tag}-before.glb")
    new = Mesh.load(dst / f"{tag}.glb")
    src = dst.parent.parent / "oblique43/release"
    if tag == "groove":
        src = dst.parent.parent / "inset/release"
    raw = Mesh.load(src / f"{tag}-before.glb")
    np.testing.assert_array_equal(raw.faces, old.faces)
    np.testing.assert_array_equal(new.faces, old.faces)
    moved = (
        np.linalg.norm(
            raw.vertices
            - Mesh.load(dst.parent.parent / f"oblique43/release/{tag}.glb").vertices,
            axis=1,
        )
        * 96
        > 0.001
    )
    i, j = old.faces.ravel(), np.roll(old.faces, 1, axis=1).ravel()
    crossing = moved[i] & ~moved[j]
    if not crossing.any():
        raise ValueError(tag)
    boundary = np.unique(np.r_[i[crossing], j[crossing]])
    ring = np.zeros(len(moved), bool)
    ring[boundary] = True
    ring[j[ring[i]]] = True
    keep = ring[i] & ring[j] & (i < j)
    i, j = i[keep], j[keep]
    n = normals(gt.vertices, gt.faces)
    for stage, obj in zip(["44", "45"], [old, new], strict=True):
        p = obj.vertices[ring]
        dist, ids, closest = igl.point_mesh_squared_distance(p, gt.vertices, gt.faces)
        tri = gt.faces[ids]
        bary = igl.barycentric_coordinates(closest, *gt.vertices[tri.T])
        target = unit((n[tri] * bary[:, :, None]).sum(1))
        k = normals(obj.vertices, obj.faces)
        diff = angle(k[ring], target)
        turn = angle(k[i], k[j])
        yield [
            tag,
            stage,
            len(p),
            diff.mean(),
            np.percentile(diff, 95),
            np.mean(turn),
            np.percentile(turn, 95),
            np.mean(np.sqrt(dist)) * 96,
        ]


if __name__ == "__main__":
    with (dst / "seams.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tag",
                "version",
                "vertices",
                "normal_mean_deg",
                "normal_p95_deg",
                "turn_mean_deg",
                "turn_p95_deg",
                "distance_mean_px",
            ]
        )
        for tag in ["ridge", "groove"]:
            w.writerows(evaluate(tag))

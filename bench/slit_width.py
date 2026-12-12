"""Alternate centerlines, tube radii, light and gap sizes. One axial cut."""

import csv
import sys

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from slit_cases import dest, root
from tube_cases import Mesh, pics, review, samples, verify

import viewsculpt


def make(idx, width):
    r, a, bend, ang = [
        (0.09, 1, 0, [32, -45, -15]),
        (0.102, 1.08, 0, [56, 30, 53]),
        (0.073, 1, 0.07, [10, 14, -75]),
    ][idx]
    obj = trimesh.creation.torus(
        major_radius=0.61, minor_radius=r, major_sections=180, minor_sections=48
    )
    x, y, z = obj.vertices.T
    phase = np.arctan2(y, x)
    obj.vertices[:, 0] += (a - 1) * 0.61 * np.cos(phase)
    obj.vertices[:, 2] += bend * np.cos(3 * phase)
    if width and idx == 1:
        # Generate two planar ends directly to avoid sliver triangles at a Boolean seam.
        theta = np.arange(48) * np.pi / 24
        rho = 0.61 + r * np.cos(theta)
        start = np.arcsin((width / 192) / rho)
        phi = np.linspace(start, 2 * np.pi - start, 181)
        xyz = np.stack(
            [
                (0.61 * (a - 1) + rho) * np.cos(phi),
                rho * np.sin(phi),
                np.broadcast_to(r * np.sin(theta), phi.shape),
            ],
            2,
        )
        centers = xyz[[0, -1]].mean(axis=1)
        verts = np.vstack([xyz.reshape(-1, 3), centers])
        grid = np.arange(181 * 48).reshape(181, 48)
        u = grid[:-1]
        v = np.roll(u, -1, 1)
        faces = np.stack([u, u + 48, v, v, u + 48, v + 48], 2).reshape(-1, 3)
        for end, curve in enumerate(grid[[0, -1]]):
            cap = np.column_stack(
                [curve, np.roll(curve, -1), np.full_like(curve, len(verts) - 2 + end)]
            )
            faces = np.vstack([faces, cap[:, ::-1] if end else cap])
        obj = trimesh.Trimesh(verts, faces, process=False)
    elif width:
        cutter = trimesh.creation.box([0.5, width / 96, 0.55]).apply_translation(
            [0.6, 0, 0]
        )
        obj = trimesh.boolean.difference([obj, cutter], engine="manifold")
    return Mesh(
        Rotation.from_euler("xyz", ang, degrees=True).apply(obj.vertices),
        np.asarray(obj.faces),
    )


def run(idx):
    with (root / f"width-{idx}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "shape",
                "width_px",
                "expected_euler",
                "observed_euler",
                "status",
                "iou",
                "depth_mae",
                "normal_deg",
                "reason",
            ]
        )
        for width in [0, 1, 2, 3, 4, 5, 7]:
            obj = make(idx, width)
            e = verify(obj, None)["euler"]
            assert e == (2 if width else 0)
            try:
                r = viewsculpt.reconstruct(
                    pics(obj), size=192, model=None, aligned=True, fusion="sweep"
                )
            except ValueError as ex:
                row = [idx, width, e, "", "rejected", "", "", "", str(ex)]
            else:
                m = Mesh.load(r.save(dest / f"width-{idx}-{width}.glb"))
                actual = verify(m, None)["euler"]
                a = review(m, dict(samples(obj)))
                row = [
                    idx,
                    width,
                    e,
                    actual,
                    "correct" if e == actual else "wrong",
                    *a[:3],
                    "",
                ]
            print(row, flush=True)
            w.writerow(row)
            f.flush()


if __name__ == "__main__":
    run(int(sys.argv[1]))

"""New procedural character sheets, ground truth kept separate from the solver."""

import numpy as np
import trimesh
from fixtures import ROOT, photo
from model_audit import names

from viewsculpt import Mesh

dest = ROOT / "audit/transfer"
tags = ("hare", "cub", "rook")


def create(tag):
    pieces = []

    def ball(center, radii, angle=0):
        s = trimesh.creation.icosphere(subdivisions=4)
        R = trimesh.transformations.rotation_matrix(np.deg2rad(angle), [0, 0, 1])[
            :3, :3
        ]
        s.vertices = (s.vertices * radii) @ R.T + center
        pieces.append(s)

    if tag == "hare":
        ball([0, 13, 3], [44, 33, 32])
        ball([0, -37, -2], [32, 37, 29])
        ball([0, -53, -32], [16, 16, 15])
        for s in [-1, 1]:
            ball([s * 22, 54, 0], [11, 34, 10], -s * 15)
            ball([s * 14, 15, 33], [5, 7, 4])
            ball([s * 6, 6, 34], [8, 6, 5])
            ball([s * 30, -29, 9], [10, 23, 11], s * 22)
            ball([s * 19, -68, 13], [17, 11, 23])
        ball([0, 9, 39], [4, 3, 3])
    if tag == "cub":
        ball([5, 35, 4], [48, 39, 38])
        ball([5, -30, 0], [39, 45, 33])
        ball([5, 22, 39], [17, 12, 9])
        ball([5, 28, 47], [7, 5, 4])
        for s in [-1, 1]:
            ball([5 + s * 34, 62, 1], [16, 17, 10])
            ball([5 + s * 17, 39, 39], [6, 6, 5])
            ball([5 + s * 36, -22, 11], [12, 23, 14], s * 24)
            ball([5 + s * 20, -68, 10], [17, 14, 22])
        # Tail extends to the left and bends upwards.
        pts = [
            [
                5 - 68 * t,
                -47 - 12 * np.sin(t * np.pi) + 14 * t,
                -19 - 30 * np.sin(t * np.pi * 0.57),
            ]
            for t in np.linspace(0, 1, 31)
        ]
        for p, q in zip(pts, pts[1:]):
            spheres = []
            for point in (p, q):
                a = trimesh.creation.icosphere(subdivisions=2, radius=11)
                a.apply_translation(point)
                spheres.append(a)
            pieces.append(trimesh.util.concatenate(spheres).convex_hull)
    if tag == "rook":
        ball([0, -22, -5], [44, 55, 38])
        ball([0, 36, 3], [37, 38, 33])
        ball([0, 26, 38], [15, 7, 17])
        for s in [-1, 1]:
            ball([s * 15, 41, 32], [8, 11, 6])
            ball([s * 15, 42, 37], [4, 5, 3])
            ball([s * 19, -72, 12], [17, 9, 21])
        ball([-48, 3, -7], [14, 37, 16], 46)
        ball([43, -25, -6], [13, 36, 15], 22)
        ball([9, 70, 0], [8, 17, 6], -32)
        ball([-6, 69, 0], [6, 14, 5], 12)
    full = trimesh.util.concatenate(pieces)
    return Mesh(full.vertices / 96, full.faces)


if __name__ == "__main__":
    from audit import plot

    models = {}
    for tag in tags:
        m = create(tag)
        folder = dest / tag
        folder.mkdir(exist_ok=True, parents=True)
        m.save(folder / "truth.glb")
        models[tag] = m
        for k in names:
            photo(*m.render(k, 192)).save(folder / (k + ".png"))
    plot("transfer/targets.png", models, ["front", "left", "top", 55])

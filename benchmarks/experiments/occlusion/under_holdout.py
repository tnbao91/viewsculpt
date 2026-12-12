"""Fresh toy with longer legs. Compare paired, staggered and raised stances."""

import numpy as np
import trimesh
from clay_five import run
from fixtures import ROOT, photo
from model_audit import names

from viewsculpt import Mesh

folder = ROOT / "audit/underside/holdout"


def make(tag):
    pieces = []

    def ellipsoid(x, y, z, rx, ry, rz, angle=0):
        obj = trimesh.creation.icosphere(subdivisions=4)
        R = trimesh.transformations.rotation_matrix(np.deg2rad(angle), [0, 0, 1])[
            :3, :3
        ]
        obj.vertices = (obj.vertices * [rx, ry, rz]) @ R.T + [x, y, z]
        pieces.append(obj)

    ellipsoid(0, 34, 0, 40, 31, 30)
    ellipsoid(0, -7, 0, 32, 35, 27)
    for s in [-1, 1]:
        ellipsoid(20 * s, 55, 0, 12, 19, 10, -s * 20)
        ellipsoid(s * 14, 39, 28, 6, 8, 4)
        ellipsoid(s * 34, -11, 5, 9, 24, 10, s * 28)
        offset = s * 8 if tag == "stagger" else 0
        lift = 11 if tag == "raised" and s == 1 else 0
        ellipsoid(s * 18, -45 + lift * 0.5, offset * 0.55, 11, 23, 11, s * 8)
        ellipsoid(s * 21, -70 + lift, 7 + offset, 14, 11, 18)
    ellipsoid(0, 29, 30, 10, 5, 7)
    t = trimesh.util.concatenate(pieces)
    return Mesh(t.vertices / 96, t.faces)


if __name__ == "__main__":
    for tag in ["paired", "stagger", "raised"]:
        print(tag, flush=True)
        p = folder / tag
        if (p / "baseline/candidate.glb").exists():
            continue
        p.mkdir(parents=True, exist_ok=True)
        truth = make(tag)
        truth.save(p / "truth.glb")
        for k in names:
            photo(*truth.render(k, 192)).save(p / (k + ".png"))
        try:
            run(p, p / "baseline")
        except ValueError as e:
            print(tag, str(e)[:200], flush=True)

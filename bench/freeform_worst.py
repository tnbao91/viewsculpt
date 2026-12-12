"""Inspect the worst unseen views from the saved CSV using the scoring rotations."""

import csv
from ast import literal_eval

import numpy as np
from freeform import Mesh, plot, reference, root

from viewsculpt.mesh import rotation


class Oriented:
    def __init__(self, version):
        self.version = version

    def render(self, key, n):
        m = models[key][self.version]
        yaw, pitch = angles[key]
        p = np.deg2rad(pitch)
        tilt = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        )
        return Mesh(m.vertices @ (tilt @ rotation(yaw)).T, m.faces).render("front", n)


with (root / "views.csv").open() as f:
    rows = list(csv.DictReader(f))
models = {}
angles = {}
for tag in ["horse", "horse-up", "armadillo", "igea"]:
    row = min(
        (
            r
            for r in rows
            if r["group"] == "novel" and r["case"] == tag and r["version"] == "audit.13"
        ),
        key=lambda r: float(r["iou"]),
    )
    angle = literal_eval(row["angle"])
    key = f"{tag} {row['angle']}"
    angles[key] = angle if isinstance(angle, tuple) else (angle, 0)
    models[key] = [reference(tag), Mesh.load(root / f"join-{tag}.glb")]
plot("freeform/worst.png", {"Ref": Oriented(0), "v13": Oriented(1)}, list(models), True)

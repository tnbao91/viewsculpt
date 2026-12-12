import csv
import sys

import numpy as np
import trimesh
from model_audit import DIR, OUT, tags

from audit import plot
from viewsculpt import Mesh

for tag in sys.argv[1:] or tags:
    rows = list(csv.DictReader((DIR / f"{tag}.csv").open()))
    objects = {
        "Target": Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
    }
    for method in dict.fromkeys(row["method"] for row in rows):
        path = DIR / f"{tag}-{method}.glb"
        mesh = trimesh.load(path, force="mesh", process=False)
        comps = trimesh.graph.connected_components(
            mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), min_len=1
        )
        objects[method] = Mesh.load(path)
        angles = [
            row
            for row in rows
            if row["method"] == method and row["angle"].lstrip("-").isdigit()
        ]
        print(
            tag,
            method,
            mesh.is_watertight,
            len(comps),
            sorted(map(len, comps), reverse=True)[:4],
            np.round(
                [
                    np.mean([float(r[k]) for r in angles])
                    for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]
                ],
                4,
            ),
            flush=True,
        )
    plot(f"fusion/{tag}.png", objects, [37, 125, -45, "top"], True)

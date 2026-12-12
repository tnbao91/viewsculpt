"""Do not use these views as optimization inputs. Measures six elevated/low views."""

import csv
import sys

import numpy as np
import trimesh
from model_audit import DIR, OUT, N, tags

from viewsculpt import Mesh
from viewsculpt.mesh import normals, render, rotation
from viewsculpt.metrics import score

angles = [(28, 34), (113, -27), (164, 55), (-72, -40), (-129, 26), (-21, -26)]


def renders(obj):
    v = obj.vertices * (N / 2)
    n = normals(v, obj.faces)
    for yaw, pitch in angles:
        p = np.deg2rad(pitch)
        tilt = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        )
        yield render(v, obj.faces, tilt @ rotation(yaw), N, n)


def assess(tag):
    folder = DIR / "oblique"
    folder.mkdir(exist_ok=True)
    truth = Mesh.load(
        DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
    )
    ref = list(renders(truth))
    with (folder / f"{tag}.csv").open("w") as file:
        writer = None
        for method in ["target", "legacy", "guard", "direct", "support"]:
            obj = (
                truth if method == "target" else Mesh.load(DIR / f"{tag}-{method}.glb")
            )
            tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
            parts = trimesh.graph.connected_components(
                tm.face_adjacency, nodes=np.arange(len(tm.faces)), min_len=1
            )
            rows = []
            for (yaw, pitch), a, b in zip(angles, ref, renders(obj)):
                row = dict(
                    asset=tag,
                    method=method,
                    yaw=yaw,
                    pitch=pitch,
                    watertight=tm.is_watertight,
                    parts=len(parts),
                    euler=tm.euler_number,
                    **score(a, b),
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                rows.append(
                    [row[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                )
            print(
                tag,
                method,
                tm.is_watertight,
                len(parts),
                tm.euler_number,
                np.round(np.mean(rows, 0), 4),
                flush=True,
            )


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        assess(tag)

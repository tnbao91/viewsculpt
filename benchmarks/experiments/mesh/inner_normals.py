"""Normal error on the hidden reference surface, sampling nearest triangle interpolation."""

import csv
import sys

import igl
import numpy as np
import trimesh
from hidden_review import Mesh, baseline, target
from hidden_score import probes
from inner_report import dst

from viewsculpt.images import unit
from viewsculpt.mesh import normals


def interpolate(m, p):
    _, indices, near = igl.point_mesh_squared_distance(p, m.vertices, m.faces)
    f = m.faces[indices]
    bary = trimesh.triangles.points_to_barycentric(m.vertices[f], near)
    return unit((normals(m.vertices, m.faces)[f] * bary[:, :, None]).sum(1))


def run(tag):
    ref = target(tag)
    p, s = probes(ref, 3571, 70000)
    p = p[~s]
    N = interpolate(ref, p)
    data = {"tag": tag, "samples": len(p)}
    for label, path in [("old", baseline(tag)), ("new", dst / f"{tag}.glb")]:
        obj = Mesh.load(path)
        angles = np.degrees(np.arccos(np.clip((N * interpolate(obj, p)).sum(1), -1, 1)))
        for key, val in [
            ("mean", angles.mean()),
            ("p95", np.percentile(angles, 95)),
            ("over45", (angles > 45).mean()),
        ]:
            data[f"{label}_{key}"] = round(float(val), 5)
    print(
        tag,
        data["old_mean"],
        data["new_mean"],
        data["old_p95"],
        data["new_p95"],
        flush=True,
    )
    return data


if __name__ == "__main__":
    rows = [run(t) for t in sys.argv[1:]]
    with open(dst / "normals.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

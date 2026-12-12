"""Bidirectional sample-to-triangle distances across the whole closed surface."""

import csv
import sys

import igl
import numpy as np
import trimesh
from detail_review import Mesh, out, reference, root, truth


def errors(a, b):
    t = trimesh.Trimesh(a.vertices, a.faces, process=False)
    p, _ = trimesh.sample.sample_surface(t, 50000, seed=761)
    distances, _, _ = igl.point_mesh_squared_distance(p, b.vertices, b.faces)
    return np.sqrt(np.maximum(distances, 0)) * 96


def check(tag):
    local = tag in ["clean-up", "double"]
    ref = truth(tag) if local else reference(tag)
    base = root.parent / "limbs" if local else root
    final = out / f"replay-{tag}.glb"
    if not final.exists():
        final = root / f"detail-{tag}.glb"
    with (out / f"{tag}-distance.csv").open("w") as h:
        writer = csv.writer(h)
        writer.writerow(
            ["version", "direction", "mean", "median", "p95", "p99", "over_1px"]
        )
        for ver, path in [("audit.16", base / f"pairs-{tag}.glb"), ("audit.17", final)]:
            m = Mesh.load(path)
            a = errors(ref, m)
            b = errors(m, ref)
            for direction, d in [
                ("to_model", a),
                ("to_reference", b),
                ("both", np.r_[a, b]),
            ]:
                values = [d.mean(), *np.percentile(d, [50, 95, 99]), (d > 1).mean()]
                writer.writerow([ver, direction, *values])
                if direction == "both":
                    print(tag, ver, np.round(values, 5), flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        check(t)

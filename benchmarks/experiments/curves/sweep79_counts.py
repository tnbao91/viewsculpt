import csv

import numpy as np
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sweep79_blind import fresh
from sweep79_fresh import new as extra
from sweep79_score import Mesh, dst, root
from sweep79_verify import new


def centers(t, k, h):
    m = Mesh.load(root / t / (k + ".glb"))
    obj = trimesh.Trimesh(m.vertices * 96, m.faces, process=False)
    section = obj.section([0, 1, 0], [0, h, 0])
    return np.array([((v.max(0) + v.min(0)) / 2)[[0, 2]] for v in section.discrete])


with (dst / "supports.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["tag", "height", "reference", "before", "ship", "max_error"])
    for t in [*fresh, "Tilted", "Screen", *new, *extra]:
        for h in [-40.25, -52.25, -60.25]:
            a, b, c = [centers(t, k, h) for k in ["truth", "before", "ship"]]
            cost = cdist(a, c)
            err = cost[linear_sum_assignment(cost)].max() if len(a) == len(c) else None
            w.writerow([t, h, len(a), len(b), len(c), err])
for files in [
    [""],
    ["blind-"],
    ["verify-"],
    ["fresh-"],
    ["", "blind-", "verify-", "fresh-"],
]:
    for suffix in ["summary", "angles"]:
        rows = [
            r
            for prefix in files
            for r in csv.DictReader((dst / (prefix + suffix + ".csv")).open())
        ]
        keys = ["depth", "iou", "normal"] + (["error"] if suffix == "summary" else [])
        z = np.asarray([[float(r[k]) for k in keys] for r in rows]).reshape(
            -1, 2, 1 if suffix == "summary" else 12, len(keys)
        )
        print(
            files,
            suffix,
            z.mean((0, 2)).round(5),
            (z[:, 1] < z[:, 0]).sum((0, 1)),
            (z[:, 1] > z[:, 0]).sum((0, 1)),
        )

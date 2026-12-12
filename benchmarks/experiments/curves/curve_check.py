"""Recheck final selection on cached paired fits and measure true centerline proximity."""

import json

import numpy as np
from curve_build import paths
from model_audit import ROOT
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

root = ROOT / "audit/lines"


def run():
    out = []
    for row in json.loads((root / "selected-stress.json").read_text()):
        idx = row["case"]
        picked = row["chosen"]
        lines = paths(picked, 192)
        t = np.linspace(0, 1, 101)
        expected = []
        for j in range(2):
            x = 21 + idx * 2 + 16 * t
            y = 12 - 11 * j + (2 + idx) * t + (0.5 + j) * np.sin(t * np.pi)
            z = 49 * np.sqrt(1 - (x / 61) ** 2 - (y / 55) ** 2)
            for sign in [-1, 1]:
                expected.append(np.c_[x * sign, y, z])

        def chamfer(a, b):
            return (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2

        gaps = np.array([[chamfer(p, q) for q in expected] for p, r in lines]).reshape(
            -1, 4
        )
        errors = gaps[linear_sum_assignment(gaps)]
        result = dict(
            case=idx,
            label=row["label"],
            accepted_pairs=len(picked),
            symmetric_mean_distances_px=errors.tolist(),
        )
        out.append(result)
        print(idx, row["label"], len(picked), errors.round(2))
    (root / "distances.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()

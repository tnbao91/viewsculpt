"""Count ray intervals of material, ignoring one-cell flakes and hairline gaps."""

import csv
import sys

import numpy as np
from crease_review import Mesh, folder, grid, load, root
from scipy.ndimage import binary_closing, binary_opening


def layers(g, axis):
    a = np.moveaxis(g, axis, 0)
    k = np.ones((2, 1, 1), bool)
    solid = binary_opening(binary_closing(a, k), k)
    return np.count_nonzero(solid[1:] & ~solid[:-1], axis=0)


def check(t):
    ref, _, old = load(t)
    p = folder / f"replay-{t}.glb"
    if not p.exists():
        p = root / f"crease-{t}.glb"
    new = Mesh.load(p)
    g = [grid(m, 192, 0, 192) for m in [ref, old, new]]
    with (folder / f"{t}-layers.csv").open("w") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "axis",
                "version",
                "reference_multi",
                "actual_multi",
                "missed_multi",
                "extra_multi",
                "disagree_inside",
                "overlap",
            ]
        )
        for axis, name in enumerate(["vertical", "lateral", "front"]):
            a, b, c = [layers(s, axis) for s in g]
            for version, x in [("audit.17", b), ("audit.18", c)]:
                mask = (a > 0) & (x > 0)
                row = [
                    name,
                    version,
                    (a > 1).sum(),
                    (x > 1).sum(),
                    ((a > 1) & (x <= 1)).sum(),
                    ((a <= 1) & (x > 1)).sum(),
                    (mask & (a != x)).sum(),
                    mask.sum(),
                ]
                w.writerow(row)
                print(t, *row, flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        check(t)

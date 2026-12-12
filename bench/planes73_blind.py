"""Fresh evaluation after package freeze. No fitting to reference mesh."""

import sys

from arms72_data import bar
from planes73_cases import box, c, render, tm

holdout = ["Crate", "Rack", "Flange", "Beaded", "Bracket"]


def build():
    crate = tm.boolean.difference(
        [box([106, 122, 86], [7, -4, 9]), box([90, 120, 70], [7, 10, 9])],
        engine="manifold",
    )
    rack = tm.boolean.union(
        [box([128, 70, 52], [0, -30, 0])]
        + [box([14, 53, 28], [x, 25, 0]) for x in [-46, 0, 46]],
        engine="manifold",
    )
    flange = tm.boolean.difference(
        [box([96, 140, 28], [-6, 4, -5])]
        + [bar((x, y, -45), (x, y, 32), 9) for x in [-36, 24] for y in [-45, 53]],
        engine="manifold",
    )
    beaded = tm.convex.convex_hull(
        (
            tm.creation.icosphere(subdivisions=3, radius=5).vertices[:, None, :]
            + box([118, 102, 74], [2, 7, -1]).vertices
        ).reshape(-1, 3)
    )
    bracket = tm.boolean.union(
        [box([138, 22, 78], [0, -54, 0]), box([22, 128, 78], [-58, -1, 0])],
        engine="manifold",
    )
    for t, m in zip(holdout, [crate, rack, flange, beaded, bracket]):
        render(t, m, light=(0.48, 0.64, 0.59), tint=(115, 184, 212))
    print("ready", flush=True)
    c.cache(holdout)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        c.run(sys.argv[1], holdout)

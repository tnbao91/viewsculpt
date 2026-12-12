"""Test previously unseen orientations of thin breaks and closed controls."""

import csv
import sys

from research_geometry import reconstruct
from scipy.spatial.transform import Rotation
from tube_cases import Mesh, dest, pics, plot, review, samples, verify
from tube_holdout import inputs, shape


def run():
    rows = []
    for name in ("slit", "ring"):
        obj = shape(name)
        for angle in [24, 60, 95, 152]:
            m = Mesh(
                Rotation.from_euler("y", angle, degrees=True).apply(obj.vertices),
                obj.faces,
            )
            for style in ["soft", "hard"]:
                data = inputs(m) if style == "soft" else pics(m)
                row = dict(name=name, angle=angle, style=style, euler="", error="")
                try:
                    r = reconstruct(
                        data, size=192, aligned=True, fusion="sweep", model=None
                    )
                    row["euler"] = verify(r.mesh, None)["euler"]
                except ValueError as e:
                    row["error"] = str(e)
                print(row, flush=True)
                rows.append(row)
    with (dest / "gaps.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fallback():
    obj = shape("slit")
    r = reconstruct(inputs(obj), size=192, aligned=True, fusion="clay")
    m = Mesh.load(r.save(dest / "clay-slit.glb"))
    print(
        r.report["initialization"],
        verify(m, None),
        review(m, dict(samples(obj))),
        flush=True,
    )
    plot(
        "tubes/release/slit.png",
        {
            "Reference": obj,
            "Rejected sweep": Mesh.load(dest.parent / "before-guard/probe-slit.glb"),
            "Clay": m,
        },
        ["front", "left", "top", 37, -45],
        True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        fallback()
    else:
        run()

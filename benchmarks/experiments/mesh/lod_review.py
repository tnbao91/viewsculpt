"""Check reloaded GLBs, including under alternate lights."""

import csv

import numpy as np
from lod_repair import issues, validate
from relight import test
from signal_audit import dest, target

from audit import plot
from viewsculpt import Mesh

root = dest.parent / "lod"


def run():
    with (root / "light.csv").open("w") as f:
        w = None
        for name in [
            "verified/otter-80000",
            "fine-1100",
            "isotropic-1100",
            "rounded-1100",
        ]:
            obj = Mesh.load(root / (name + ".glb"))
            validate(obj, 2)
            if issues(obj)[0].size:
                raise ValueError(name)
            for a in ["front", 37, -40]:
                row = dict(name=name, angle=a, **test(obj, a))
                if w is None:
                    w = csv.DictWriter(f, fieldnames=row)
                    w.writeheader()
                w.writerow(row)
                print(
                    name,
                    a,
                    *[
                        round(row[k], 3)
                        for k in ["lines_mae", "overall_mae", "rough", "line_corr"]
                    ],
                )
    for tag, center, scale in [
        ("otter", [-0.065, 0.375, 0], 1.67),
        ("knight", [0, 0.48, 0], 1.9),
    ]:
        items = {"Reference": target()[0]} if tag == "otter" else {}
        items["Prior"] = Mesh.load(dest / "verified" / tag / "candidate.glb")
        items["Repair + 80k"] = Mesh.load(root / "verified" / f"{tag}-80000.glb")
        if tag == "otter":
            for label in ["fine", "isotropic", "rounded"]:
                items[label + " 80k"] = Mesh.load(root / (label + "-1100.glb"))
        plot(
            f"lod/{tag}-review.png",
            {
                k: Mesh((o.vertices - np.array(center)) * scale, o.faces)
                for k, o in items.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    run()

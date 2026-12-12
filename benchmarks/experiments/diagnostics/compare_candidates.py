"""Render selected candidates and measure topology and held-out errors."""

import csv
import sys

from model_audit import DIR, OUT, tags

from audit import plot
from viewsculpt import Mesh


def report(tag, methods):
    with (DIR / (tag + ".csv")).open() as f:
        data = list(csv.DictReader(f))
    objects = {
        "Target": Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
    }
    for method in methods:
        path = DIR / f"{tag}-{method}.glb"
        obj = Mesh.load(path)
        objects[method] = obj
        rows = [r for r in data if r["method"] == method]
        assert len(rows) == 12
        print(
            tag,
            method,
            [
                (r["angle"], round(float(r["depth_mae"]), 2))
                for r in rows
                if not r["angle"].lstrip("-").isdigit()
            ],
        )
    plot(f"fusion/{tag}-focus.png", objects, [37, 125, -45, "front"], True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        report(tag, ["legacy", "guard", "direct"])

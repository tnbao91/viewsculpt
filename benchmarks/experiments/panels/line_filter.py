import csv

import numpy as np
from fusion_report import summarize
from micro_surface import divide, mark, solve
from model_audit import OUT, ROOT, names
from relight import test
from signal_audit import dest, target
from weighted_audit import topology

from audit import plot
from viewsculpt import Mesh, prepare


def run():
    truth, _ = target()
    base = Mesh.load(ROOT / "audit/weighted/trial/weighted-support.glb")
    inputs = prepare({a: OUT / "otter" / f"{a}.png" for a in names}, 384, aligned=True)
    fine = divide(base, mark(base, inputs))
    objects = {"Target": truth, "Base": base, "PNG": Mesh.load(dest / "PNG.glb")}
    with (dest / "line.csv").open("w") as file:
        writer = None
        for name, bend, steps in [
            ("Base", 0, 0),
            ("PNG", 520, 0),
            ("Tangent", 520, 4),
            ("Regularized", 1750, 4),
        ]:
            if steps:
                obj = solve(fine, inputs, steps=steps, bending=bend, directional=True)
                obj.save(dest / f"{name}.glb")
                objects[name] = Mesh.load(dest / f"{name}.glb")
            obj = objects[name]
            stats = summarize(obj, truth)
            topo = topology(obj)
            for angle in ["front", 37, -40]:
                row = dict(name=name, angle=angle, **topo, **stats, **test(obj, angle))
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                print(
                    name,
                    angle,
                    *[
                        round(float(row[k]), 3)
                        for k in [
                            "iou",
                            "normal_deg",
                            "overall_mae",
                            "lines_mae",
                            "rough",
                            "line_corr",
                        ]
                    ],
                    flush=True,
                )
    zoom = {
        k: Mesh((v.vertices - np.array([-0.07, 0.375, 0])) * 1.75, v.faces)
        for k, v in objects.items()
    }
    plot("micro/line.png", zoom, ["front", 37, -40])


if __name__ == "__main__":
    run()

import csv
import sys

import numpy as np
from fixtures import OUT, ROOT, photo
from fusion_report import summarize
from micro_surface import divide, mark, solve
from model_audit import names
from signal_audit import dest, detail
from weighted_audit import topology

from audit import plot
from viewsculpt import Mesh, prepare


def run(tag):
    truth = Mesh.load(
        OUT / tag / "truth.glb" if tag != "pot" else ROOT / "audit/fusion/pot-truth.glb"
    )
    base = Mesh.load(
        ROOT / "audit/weighted/trial/weighted-support.glb"
        if tag == "otter"
        else ROOT / f"audit/weighted/{tag}-policy.glb"
    )
    views = prepare(
        {name: photo(*truth.render(name, 384)) for name in names}, 384, aligned=True
    )
    flags = mark(base, views)
    split = divide(base, flags)
    print(tag, len(base.faces), flags.mean(), len(split.faces), flush=True)
    models = {"Reference": truth}
    with (dest / f"{tag}.csv").open("w") as file:
        writer = None
        for title in ["base", "split", "coarse-fit", "fine-fit"]:
            obj = base if title in ["base", "coarse-fit"] else split
            if "fit" in title:
                obj = solve(obj, views)
                path = dest / f"{tag}-{title}.glb"
                obj.save(path)
                obj = Mesh.load(path)
                models[title] = obj
            elif title == "base":
                models[title] = obj
            report = dict(
                asset=tag,
                method=title,
                faces=len(obj.faces),
                **topology(obj),
                **summarize(obj, truth),
            )
            if tag == "otter":
                for angle in ["front", 37, -40]:
                    stats = detail(obj.render(angle, 384), 384, angle)
                    report.update({f"{angle}_{k}": v for k, v in stats.items()})
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=report)
                writer.writeheader()
            writer.writerow(report)
            file.flush()
            print(
                title,
                report["watertight"],
                [
                    round(report[k], 4)
                    for k in (
                        "iou",
                        "normal_deg",
                        "front_detail",
                        "front_normal",
                        "front_light",
                        "front_line_corr",
                        "37_normal",
                        "-40_normal",
                    )
                    if k in report
                ],
                flush=True,
            )
    if tag == "otter":
        models = {
            name: Mesh((m.vertices - np.array([-0.07, 0.37, 0])) * 1.92, m.faces)
            for name, m in models.items()
        }
    plot(f"micro/{tag}.png", models, ["front", 37, -40])


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["otter", "pot", "panel"]:
        run(tag)

import csv
import json
import sys

import numpy as np
from fusion_report import summarize
from lod_audit import dest, inspect, micro
from lod_repair import decimate, fix, issues
from model_audit import OUT
from signal_audit import detail

from audit import plot
from viewsculpt import Mesh


def run(tag):
    folder = dest / "verified"
    folder.mkdir(exist_ok=True)
    src = Mesh.load(micro / "verified" / tag / "candidate.glb")
    truth = Mesh.load(OUT / "otter/truth.glb") if tag == "otter" else src
    fixed, history = fix(src)
    print(tag, "initial", history, flush=True)
    orig = inspect(src)
    models = {"Previous": src}
    with (folder / f"{tag}.csv").open("w") as file:
        writer = None
        for count in [len(src.faces), 80000, 40000, 20000, 10000]:
            name = "repaired" if count == len(src.faces) else str(count)
            candidate = fixed if name == "repaired" else decimate(fixed, count)
            obj, repair = fix(candidate)
            path = folder / f"{tag}-{name}.glb"
            obj.save(path)
            obj = Mesh.load(path)
            bad, check = issues(obj)
            stats = inspect(obj)
            if (
                len(bad)
                or stats["tiny"]
                or not stats["watertight"]
                or not stats["winding"]
                or any(stats[k] != orig[k] for k in ("components", "euler"))
            ):
                raise ValueError((name, check, stats))
            row = dict(
                tag=tag,
                name=name,
                faces=len(obj.faces),
                bytes=path.stat().st_size,
                repair=json.dumps(history if name == "repaired" else repair),
                **stats,
                **check,
                **summarize(obj, truth),
            )
            if tag == "otter":
                for angle in ["front", 37, -40]:
                    row.update(
                        {
                            f"{angle}_{k}": v
                            for k, v in detail(
                                obj.render(angle, 384), 384, angle
                            ).items()
                        }
                    )
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(
                tag,
                name,
                len(obj.faces),
                len(repair) - 1,
                *(
                    round(float(row[k]), 4)
                    for k in ["iou", "depth_mae", "normal_deg", "front_line_corr"]
                    if k in row
                ),
                flush=True,
            )
            if count != 80000:
                models[name] = obj
    center, scale = ([-0.07, 0.375, 0], 1.7) if tag == "otter" else ([0, 0.48, 0], 1.9)
    plot(
        f"lod/verified/{tag}.png",
        {
            k: Mesh((v.vertices - np.array(center)) * scale, v.faces)
            for k, v in models.items()
        },
        ["front", 37, -40],
    )


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["otter", "knight"]:
        run(tag)

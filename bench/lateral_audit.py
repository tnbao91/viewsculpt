"""Hold the five-view visual hull constant. Vary support estimation and top carving."""

import csv
import sys

from fusion_report import summarize
from model_audit import tags
from select_mesh import rank
from weighted_audit import dest, load_views, topology, weighted

from audit import plot
from viewsculpt import Mesh


def run(tag):
    truth, views = load_views(tag)
    folder = dest / "lateral"
    folder.mkdir(exist_ok=True)
    models = {"Target": truth, "policy": Mesh.load(dest / f"{tag}-policy.glb")}
    with (folder / f"{tag}.csv").open("w") as file:
        writer = None
        for method in ["direct", "support"]:
            for variant in ["all", "rows", "mask"]:
                title = method + "-" + variant
                if variant == "all":
                    obj = Mesh.load(dest / f"{tag}-weighted-{method}.glb")
                else:
                    path = folder / f"{tag}-{title}.glb"
                    weighted(
                        views, method, lateral=True, top_mask=variant == "mask"
                    ).save(path)
                    obj = Mesh.load(path)
                row = dict(
                    asset=tag,
                    method=title,
                    **topology(obj),
                    **rank(views, obj),
                    **summarize(obj, truth),
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                if variant != "all":
                    models[title] = obj
                print(
                    tag,
                    title,
                    row["components"],
                    *(
                        round(float(row[k]), 4)
                        for k in [
                            "loss",
                            "iou",
                            "depth_mae",
                            "normal_deg",
                            "front_detail",
                        ]
                    ),
                    flush=True,
                )
    plot(f"weighted/lateral/{tag}.png", models, [37, 125, "front", "top"], True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)

"""Use all silhouettes and normals but calibrate depth from fewer cameras."""

import csv
import sys

from fusion_report import summarize
from interior_audit import compare
from select_mesh import rank
from weighted_audit import dest, load_views, topology, weighted

from audit import plot
from viewsculpt import Mesh


def run(tag):
    folder = dest / "subset"
    folder.mkdir(exist_ok=True)
    truth, views = load_views(tag)
    objects = {"Target": truth}
    with (folder / f"{tag}.csv").open("w") as file:
        writer = None
        for title, side in [
            ("policy", None),
            ("both", ["left", "right"]),
            ("left", ["left"]),
            ("right", ["right"]),
        ]:
            if side is None:
                obj = Mesh.load(dest / f"{tag}-policy.glb")
            else:
                path = folder / f"{tag}-{title}.glb"
                weighted(
                    views, "direct", lateral=True, projection=["front", "back", *side]
                ).save(path)
                obj = Mesh.load(path)
            objects[title] = obj
            row = dict(
                asset=tag,
                method=title,
                **topology(obj),
                **rank(views, obj),
                **summarize(obj, truth),
                **compare(truth.render(size=192), obj.render(size=192)),
            )
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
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
                        "interior_corr",
                    ]
                ),
                flush=True,
            )
    plot(f"weighted/subset/{tag}.png", objects, [37, 125, "front", "top"], True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["otter", "pot", "bowl", "loop"]:
        run(tag)

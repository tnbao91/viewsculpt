"""Fixed starting mesh and AI predictions. Compare native and upsampled image evidence."""

import csv
import sys

import numpy as np
from fixtures import photo
from fusion_report import summarize
from interior_audit import compare
from model_audit import N
from scipy import ndimage as nd
from weighted_audit import dest, load_views, topology

from audit import plot
from viewsculpt import Mesh, View
from viewsculpt.images import unit
from viewsculpt.refine import refine

folder = dest / "detail"
folder.mkdir(exist_ok=True)


def magnify(v, ref, native):
    def up(x):
        return nd.zoom(
            x, [2, 2] + [1] * (x.ndim - 2), order=1, grid_mode=True, mode="nearest"
        )

    if native:
        z, p = ref.render(v.name, N * 2)
        rgb = np.asarray(photo(z, p))[:, :, :3].copy()
        mask = np.isfinite(z)
    else:
        rgb = up(v.rgb)
        mask = up(v.mask.astype(float)) > 0.5
    return View(v.name, rgb, mask, unit(up(v.normal)), None)


def run(tag):
    truth, views = load_views(tag)
    base = Mesh.load(dest / f"{tag}-policy.glb")
    objects = {"Target": truth, "Start": base}
    with (folder / f"{tag}.csv").open("w") as file:
        writer = None
        for name, native in [("start", None), ("upsample", False), ("native", True)]:
            obj = base
            if native is not None:
                large = [magnify(v, truth, native) for v in views]
                pts, trace = refine(base.vertices * N, base.faces, large, 4, 1.0)
                obj = Mesh(pts / N, base.faces)
                path = folder / f"{tag}-{name}.glb"
                obj.save(path)
                obj = Mesh.load(path)
                objects[name] = obj
                print(name, [round(float(x["cost"]), 4) for x in trace], flush=True)
            row = dict(
                asset=tag,
                method=name,
                **topology(obj),
                **summarize(obj, truth),
                **compare(truth.render(size=2 * N), obj.render(size=2 * N)),
            )
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            print(
                tag,
                name,
                *(
                    round(float(row[k]), 4)
                    for k in [
                        "iou",
                        "depth_mae",
                        "normal_deg",
                        "front_detail",
                        "interior_corr",
                        "shading_mae",
                    ]
                ),
                flush=True,
            )
    if tag == "otter":
        objects = {
            name: Mesh((obj.vertices - np.array([-0.08, 0.405, 0])) * 1.55, obj.faces)
            for name, obj in objects.items()
        }
    plot(f"weighted/detail/{tag}.png", objects, ["front", 37, -40], False)


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["otter", "pot", "panel"]:
        run(tag)

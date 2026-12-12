"""One-pass CPU solver. Measure the cost of omitting views and changing objects."""

import csv
import sys

from fusion_report import summarize
from inverse_stages import stages
from inverse_trial import dest
from lod_repair import issues, validate
from model_audit import DIR, OUT, ROOT, names, photo, tags
from paint_guard import inspect

from audit import plot
from viewsculpt import Mesh, prepare


def main(tag, variant=False):
    prefix = "both-" if variant else ""
    real = tag == "otter"
    gt = Mesh.load(DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb")
    src = Mesh.load(
        ROOT
        / "audit/weighted"
        / ("trial/weighted-support.glb" if real else tag + "-weighted-support.glb")
    )
    views = prepare(
        {
            k: OUT / tag / f"{k}.png" if real else photo(*gt.render(k, 192))
            for k in names
        },
        384,
        aligned=True,
    )
    print(tag, [v["reason"] for v in inspect(src, views).values()], flush=True)
    euler = validate(src)
    models = {"Reference": gt, "Start": src}
    with (dest / f"{prefix}{tag}.csv").open("w") as f:
        writer = None
        for name, used in [("src", []), ("five", views)] + (
            [
                ("front-only", views[:1]),
                ("no-top", views[:-1]),
                ("no-sides", [views[i] for i in (0, 2, 4)]),
            ]
            if real and not variant
            else []
        ):
            m = src
            try:
                if used:
                    m = next(stages(src, used, 16, grazing=variant, pooled=variant))
                    path = dest / f"{prefix}{tag}-{name}.glb"
                    m.save(path)
                    m = Mesh.load(path)
                    validate(m, euler)
                    if issues(m)[0].size:
                        raise ValueError("intersections")
                    models[name] = m
                row = dict(tag=tag, method=name, tri=len(m.faces), **summarize(m, gt))
                print(row, flush=True)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            except ValueError as e:
                print(tag, name, e, flush=True)
    plot(f"inverse/{prefix}{tag}.png", models, ["front", 37, -40])


if __name__ == "__main__":
    for tag in [x for x in sys.argv[1:] if x != "--both"] or tags:
        main(tag, "--both" in sys.argv)

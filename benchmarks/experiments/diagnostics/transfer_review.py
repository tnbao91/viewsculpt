"""Re-open each trial and score inputs separately from unseen camera directions."""

import csv

import numpy as np
from lod_repair import issues, validate
from model_audit import names
from oblique_audit import angles, renders
from transfer_shapes import dest, tags

from audit import plot
from viewsculpt import Mesh
from viewsculpt.metrics import score

yaws = [37, 65, 125, 155, -135, -45]


def samples(m):
    for k in names:
        yield k, m.render(k, 192)
    for k, p in zip(angles, renders(m)):
        yield str(k), p
    for k in yaws:
        yield str(k), m.render(k, 192)


def review(folder, methods, label):
    truth = Mesh.load(folder / "truth.glb")
    refs = dict(samples(truth))
    models = {"Target": truth}
    rows = []
    for method in methods:
        path = folder / (method + ".glb")
        if not path.exists():
            continue
        m = Mesh.load(path)
        models[method] = m
        try:
            euler = validate(m)
        except ValueError:
            euler = "invalid"
        stats = issues(m)[1]
        for k, p in samples(m):
            rows.append(
                dict(
                    asset=folder.name,
                    method=method,
                    angle=k,
                    group="input" if k in names else "novel",
                    faces=len(m.faces),
                    euler=euler,
                    **stats,
                    **score(refs[k], p),
                )
            )
        sub = rows[-12:]
        print(
            folder.name,
            method,
            euler,
            stats["pairs"],
            *[
                round(np.mean([r[key] for r in sub]), 4)
                for key in ["iou", "depth_mae", "normal_deg", "detail_corr"]
            ],
            round(min(r["iou"] for r in sub), 4),
            round(np.mean([r["iou"] for r in rows[-17:-12]]), 4),
            flush=True,
        )
    plot(f"transfer/{folder.name}/{label}.png", models, ["front", 37, -45, 125])
    plot(f"transfer/{folder.name}/{label}-mask.png", models, names, True)
    return rows


def run(methods, label):
    rows = []
    for tag in tags:
        rows.extend(review(dest / tag, methods, label))
    with (dest / (label + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run(["library", "weighted", "photo", "shared", "edge", "joint"], "trials")

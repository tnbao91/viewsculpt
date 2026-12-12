"""Score reopened exports on fixed inputs, independent views and horizontal sections."""

import csv
import json

import numpy as np
from body_probe import grid
from freeform import Mesh, plot, reference, root, samples, tags, verify
from topo_probe import OUT, names

from viewsculpt.metrics import score

controls = "cow closed bunny bone otter loop panel seal".split()


def evaluate(tag, rows):
    if tag in controls:
        p = root.parent / "organic" / tag / "reference.glb"
        ref = Mesh.load(p if p.exists() else OUT / tag / "truth.glb")
        old = root.parent / "tracks/release" / f"{tag}.glb"
    else:
        ref = reference(tag)
        old = root / f"rescue-{tag}.glb"
    views = dict(samples(ref))
    models = {"Reference": ref}
    for version, path in [
        ("audit.6" if tag in controls else "audit.9", old),
        ("audit.11", root / f"relight-{tag}.glb")
        if tag in controls
        else ("audit.13", root / f"join-{tag}.glb"),
    ]:
        if not path.exists():
            print(tag, version, "NO EXPORT")
            continue
        m = Mesh.load(path)
        models[version] = m
        stats = verify(m, None)
        values = []
        for k, pair in samples(m):
            z = views[k][0]
            a, b = np.isfinite(z), np.isfinite(pair[0])
            s = score(views[k], pair)
            group = "input" if k in names else "novel"
            rows.writerow(
                [
                    tag,
                    version,
                    group,
                    k,
                    (a & ~b).sum(),
                    (b & ~a).sum(),
                    s["iou"],
                    s["depth_mae"],
                    s["normal_deg"],
                    s["detail_corr"],
                    s["detail_mae"],
                ]
            )
            if group == "novel":
                values.append(
                    [s["iou"], s["depth_mae"], s["normal_deg"], s["detail_corr"]]
                )
        vol = None
        if tag in ["spot", "armadillo", "horse", "horse-up", "igea"]:
            a, b = [grid(x, 192, 0, 192) for x in [ref, m]]
            vol = round((a & b).sum() / (a | b).sum(), 5)
        print(
            tag,
            version,
            json.loads(path.with_suffix(".json").read_text())["initialization"],
            stats,
            np.mean(values, 0).round(5),
            "volume",
            vol,
            flush=True,
        )
    if tag not in controls or tag in ["otter", "closed"]:
        plot(f"freeform/review-{tag}.png", models, ["front", 37, 125, -45], True)
        plot(f"freeform/masks-{tag}.png", models, names, True)


if __name__ == "__main__":
    with (root / "views.csv").open("w") as f:
        rows = csv.writer(f)
        rows.writerow(
            "case version group angle missing extra iou depth normal detail_corr detail_mae".split()
        )
        for tag in [*tags, "horse", "horse-up", *controls, "igea"]:
            evaluate(tag, rows)

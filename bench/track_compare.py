"""Measure the exported meshes after reopening, using reference only for scoring."""

import csv
import json
import sys

import numpy as np
from body_build import verify
from filter_trial import review
from topo_probe import names
from track_cases import dest as out
from track_cases import extra, root
from track_cases import shape as truth
from transfer_review import samples

from audit import plot
from viewsculpt import Mesh
from viewsculpt.metrics import score


def compare(tag, writer, details):
    ref = truth(tag)
    refs = dict(samples(ref))
    models = {"Reference": ref}
    target = verify(ref, None)["euler"]
    for ver, label in [("sweep", "audit.5"), ("tracks", "audit.6")]:
        p = out / f"{ver}-{tag}.glb"
        if ver == "sweep" and tag not in extra:
            p = root.parent / "sweep/release" / p.name
        if not p.exists():
            print(tag, ver, "no output", flush=True)
            continue
        obj = Mesh.load(p)
        s = verify(obj, None)
        meta = json.loads(p.with_suffix(".json").read_text())
        v = review(obj, refs)
        print(tag, label, target, s, meta["initialization"], v.round(5), flush=True)
        writer.writerow(
            [
                tag,
                label,
                target,
                s["euler"],
                s["faces"],
                s["pairs"],
                s["meshlab_faces"],
                meta["initialization"],
                *v,
            ]
        )
        for k, img in samples(obj):
            if k in names:
                continue
            a = np.isfinite(refs[k][0])
            b = np.isfinite(img[0])
            q = score(refs[k], img)
            details.writerow(
                [
                    tag,
                    label,
                    k,
                    int((a & ~b).sum()),
                    int((b & ~a).sum()),
                    q["iou"],
                    q["depth_mae"],
                    q["normal_deg"],
                ]
            )
        models[label] = obj
    plot(f"tracks/release/{tag}.png", models, ["front", 37, 125, -45], True)


if __name__ == "__main__":
    with (out / "metrics.csv").open("w") as f, (out / "views.csv").open("w") as g:
        w = csv.writer(f)
        d = csv.writer(g)
        w.writerow(
            "case version reference_euler euler faces pairs meshlab_faces picked iou depth normal detail_corr detail_mae".split()
        )
        d.writerow("case version angle missing excess iou depth normal".split())
        for tag in sys.argv[1:] or ["trio", "original", "turn", "side", "fork", *extra]:
            compare(tag, w, d)

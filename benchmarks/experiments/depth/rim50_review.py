"""Evaluate the shipped mesh pairs on five inputs and 12 novel views."""

import json
import shutil
import sys

import edge49_maps as maps
import edge49_review as review
import numpy as np
from body_build import verify
from edge49_case import dst as previous
from edge49_case import images as original
from edge49_case import model as archived
from hidden_score import distances, probes
from rim50_run import images, root
from transfer_review import names, samples

from viewsculpt import Mesh, prepare
from viewsculpt.clay import measure
from viewsculpt.metrics import score

dst = root / "release"
tags = ["console"] + [f"p{i}" for i in range(12)]


def model(t):
    return archived(t) if t == "console" else Mesh.load(root / t / "truth.glb")


def run(t):
    print(t, flush=True)
    old = previous / "console.glb" if t == "console" else root / t / "before.glb"
    shutil.copyfile(old, dst / f"{t}-before.glb")
    info = json.loads((dst / f"{t}.json").read_text())["recess"]
    evaluate(t, dst, model, original(t) if t == "console" else images(t), info, 2)


def evaluate(t, dst, model, files, info, expected=None):
    a, b = Mesh.load(dst / f"{t}-before.glb"), Mesh.load(dst / f"{t}.glb")
    if not info["selected"]:
        np.testing.assert_array_equal(a.faces, b.faces)
        np.testing.assert_array_equal(a.vertices, b.vertices)
    check = verify(b, expected)
    print(info, check, flush=True)
    vs = prepare(files, 192, aligned=True)
    gt = model(t)
    truth = dict(samples(gt))
    p, visible = probes(gt, 72341, 100000)
    rows = []
    metrics = []
    err = {}
    for stage, m in [("before", a), ("after", b)]:
        d = distances(m, p)
        rev = distances(gt, probes(m, 72341, 100000)[0])
        data = dict(samples(m))
        mask = 0
        for v in vs:
            np.testing.assert_array_equal(np.isfinite(truth[v.name][0]), v.mask)
            miss = np.isfinite(data[v.name][0]) ^ v.mask
            if stage == "before":
                err[v.name] = miss
            else:
                assert not (miss & ~err[v.name]).any()
            mask += int(miss.sum())
        for k, ref in truth.items():
            z = data[k][0]
            ok = np.isfinite(z) & np.isfinite(ref[0])
            rows.append(
                dict(
                    tag=t,
                    stage=stage,
                    view=k,
                    group="input" if k in names else "novel",
                    mask_xor=int((np.isfinite(z) ^ np.isfinite(ref[0])).sum()),
                    all_mae=np.abs(z[ok] - ref[0][ok]).mean(),
                    **score(ref, data[k]),
                )
            )
        novel = [r for r in rows if r["group"] == "novel" and r["stage"] == stage]
        metrics.append(
            dict(
                tag=t,
                stage=stage,
                mask=mask,
                depth=np.mean([r["depth_mae"] for r in novel]),
                normal=np.mean([r["normal_deg"] for r in novel]),
                iou=np.mean([r["iou"] for r in novel]),
                sym=(d.mean() + rev.mean()) / 2,
                visible=d[visible].mean(),
                hidden=d[~visible].mean() if (~visible).any() else np.nan,
                p95=np.percentile(d, 95),
                hidden_samples=int((~visible).sum()),
                photo=measure(m, vs),
                selected=info["selected"],
            )
        )
    review.save(dst / f"{t}-metrics.csv", metrics)
    review.save(dst / f"{t}-scores.csv", rows)
    maps.dst = dst
    maps.model = model
    maps.build(t)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        review.dst = dst
        review.tags = tags
        review.summary()
    else:
        for t in sys.argv[1:]:
            run(t)

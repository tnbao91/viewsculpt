"""Audit the exported mesh, explicitly checking for identical-image ambiguity."""

import csv
import shutil

import numpy as np
from hidden_score import distances, probes
from transfer_review import names, samples
from well47_case import Mesh, baseline, dst, model, out, pics, tags, verify, viewsculpt

from viewsculpt import well
from viewsculpt.images import prepare
from viewsculpt.metrics import score

assert "/well47/final/isolate/" in viewsculpt.__file__
for name, img in pics(model("high")).items():
    np.testing.assert_array_equal(np.asarray(img), np.asarray(pics(model("low"))[name]))
    print(name, "identical")
rows = []
metrics = []
for tag in [
    "mug",
    "low",
    "high",
    "slim",
    "solid",
    "measured",
    *[t for t in tags if t not in ["low", "mug", "high", "slim", "solid"]],
]:
    t = "high" if tag == "measured" else tag
    gt = model(t)
    vs = prepare(pics(gt), 192, aligned=True)
    m = Mesh.load(baseline(t))
    try:
        b, info = well.refine(m, vs, 0.236 if tag == "measured" else None)
    except ValueError as exc:
        b, info = m, dict(selected=False, reason=str(exc))
    print(tag, info, flush=True)
    if t not in ["mug", "low", "high", "slim"]:
        assert not info["selected"]
    if t not in ["mug", "low", "high", "slim", "solid", "wave", "cup"]:
        continue
    full = out / ("measured.glb" if tag == "measured" else f"{t}-full.glb")
    alt = Mesh.load(full)
    np.testing.assert_array_equal(alt.vertices, b.vertices)
    np.testing.assert_array_equal(alt.faces, b.faces)
    print(tag, "full match", verify(alt, 0 if tag != "wave" else 2))
    shutil.copyfile(full, dst / f"{tag}.glb")
    shutil.copyfile(full.with_suffix(".json"), dst / f"{tag}.json")
    shutil.copyfile(baseline(t), dst / f"{tag}-before.glb")
    ref = dict(samples(gt))
    p, s = probes(gt, 91671, 100000)
    for stage, obj in [("before", m), ("after", alt)]:
        d = distances(obj, p)
        q, _ = probes(obj, 91671, 100000)
        reverse = distances(gt, q)
        data = dict(samples(obj))
        for name, truth in ref.items():
            z = data[name][0]
            if name in names and stage == "after":
                np.testing.assert_array_equal(
                    np.isfinite(z), np.isfinite(m.render(name, 192)[0])
                )
            ok = np.isfinite(z) & np.isfinite(truth[0])
            rows.append(
                dict(
                    tag=tag,
                    stage=stage,
                    view=name,
                    group="input" if name in names else "novel",
                    all_mae=abs(z[ok] - truth[0][ok]).mean(),
                    **score(truth, data[name]),
                )
            )
        sel = [
            r
            for r in rows
            if r["tag"] == tag and r["stage"] == stage and r["group"] == "novel"
        ]
        z = data["top"][0]
        y, x = np.indices(z.shape)
        center = (x - 95.5) ** 2 + (y - 95.5) ** 2 < 18**2
        metrics.append(
            dict(
                tag=tag,
                stage=stage,
                floor_mae=abs(z[center] - ref["top"][0][center]).mean(),
                novel_depth=np.mean([a["depth_mae"] for a in sel]),
                novel_normal=np.mean([a["normal_deg"] for a in sel]),
                sym=(d.mean() + reverse.mean()) / 2,
                hidden=d[~s].mean(),
                p95=np.percentile(d, 95),
            )
        )
        print(tag, stage, np.round(list(metrics[-1].values())[2:], 4), flush=True)
for file, items in [("views", rows), ("summary", metrics)]:
    with (dst / f"{file}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)

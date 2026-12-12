"""Paired scores of reloaded exports. Translation is known only in the benchmark."""

import csv
import json
import sys

import numpy as np
from arch_fixture import names
from detail_distance import errors
from freeform import Mesh, samples, verify
from register_build import cases, out
from register_cases import root, truth

from audit import plot
from viewsculpt.images import ROT
from viewsculpt.metrics import score

dest = root / "release"


def centered(obj):
    v = obj.vertices
    return Mesh(v - (v.min(0) + v.max(0)) / 2, obj.faces)


def compare(tag):
    target = dest / f"{tag}.glb"
    info = json.loads(target.with_suffix(".json").read_text())["registration"]
    offsets = {}
    for k, shift in info["shifts_yx"].items():
        dy, dx = np.array(shift) + cases[tag].get(k, (0, 0))
        for axis, coord in zip(ROT[k][:2], [dx, -dy], strict=True):
            i = abs(axis).argmax()
            val = int(coord * axis.sum())
            assert offsets.setdefault(i, val) == val
    world = np.array([offsets[i] for i in range(3)])
    print(tag, world, flush=True)
    ref = truth(tag)
    refs = dict(samples(ref))
    assert len(refs) == 17
    raw = Mesh.load(out / "shift-pig.glb" if tag == "pig" else root / f"raw-{tag}.glb")
    auto = Mesh.load(target)
    base = Mesh.load(
        (out.parent / "arches" if tag == "tortoise" else out) / f"hermite-{tag}.glb"
    )
    models = {"nominal": base, "raw": raw, "auto": auto}
    for method, obj in [("raw", raw), ("auto", auto)]:
        print(method, verify(obj, None), flush=True)
        if world.any():
            models[method + "-local"] = Mesh(obj.vertices - world / 96, obj.faces)
    for method in ("nominal", "raw", "auto"):
        models[method + "-center"] = centered(models[method])
    rows = []
    for label, m in models.items():
        if label == "nominal-center":
            ref = centered(ref)
            refs = dict(samples(ref))
        d = np.r_[errors(m, ref), errors(ref, m)]
        novel = []
        for k, pair in samples(m):
            a, b = np.isfinite(refs[k][0]), np.isfinite(pair[0])
            group = "input" if k in names else "novel"
            r = score(refs[k], pair)
            rows.append(
                dict(
                    tag=tag,
                    method=label,
                    view=k,
                    group=group,
                    missing=(a & ~b).sum(),
                    extra=(b & ~a).sum(),
                    **r,
                )
            )
            if group == "novel":
                novel.append(
                    [r[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                )
        assert len(novel) == 12
        print(
            tag,
            label,
            np.round(np.r_[np.mean(novel, 0), d.mean(), np.percentile(d, 95)], 6),
            flush=True,
        )
    with (dest / f"{tag}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    chart = {"Reference": truth(tag), "Shifted": raw, "Auto": auto}
    if world.any():
        chart["Auto - offset"] = models["auto-local"]
    plot(
        f"register/release/{tag}-center.png",
        {
            "Reference": ref,
            "Shifted": models["raw-center"],
            "Auto": models["auto-center"],
        },
        ["front", "left", 37, -45],
        True,
    )
    plot(f"register/release/{tag}.png", chart, ["front", "left", 37, -45], True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or cases:
        compare(tag)

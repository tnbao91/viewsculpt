"""Validate each deformation level on the reopened mesh with fixed lighting."""

import json

import numpy as np
from body_build import verify
from edge_select import loss
from filter_build import protect
from lamp import lights
from lod_repair import fix
from review_glb import compare_masks
from warp_grid import refine

from viewsculpt import Mesh


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def pins(src, folder, relief):
    parts = read(folder / "features/parts/parts.json")
    locks = parts.get("parts", []) + parts.get("secondary", [])
    rows = read(folder / "features/lines/curves.json").get("accepted", [])
    extra = read(folder / "ridges/decision.json")
    if extra.get("status") == "accepted":
        rows += extra["accepted"]
    fitted = read(relief / "decision.json")
    if fitted.get("status") == "accepted":
        for attempt in fitted["attempts"]:
            if "geometry" in attempt and "rejected" not in attempt:
                locks += attempt["parts"]
    return protect(src, locks, rows)


def masks(mesh, views):
    return [
        compare_masks(v.mask, np.isfinite(mesh.render(v.name, 192)[0])) for v in views
    ]


def supported(gain, before, after):
    return bool(
        np.isfinite(gain).all()
        and gain.sum() > 0
        and min(gain) > -gain.sum() * 0.04
        and all(
            b["iou"] >= max(0.94, a["iou"] - 0.002)
            and not any(h["filled_fraction"] > 0.5 for h in b["gaps"])
            for a, b in zip(before, after, strict=True)
        )
    )


def process(path, views, folder, dest, expected, relief=None, curvature=False):
    dest.mkdir(parents=True)
    src = Mesh.load(path)
    light = lights(src, views)
    base = loss(src, views, light)
    before = masks(src, views)
    fixed = pins(src, folder, relief or folder / "relief")
    record = dict(
        pinned=int(fixed.sum()), source_loss=base.tolist(), levels=[], selected=None
    )
    tv = 0
    if curvature:
        from warp_bend import energy

        tv = 800 if energy(src)[3] > 0.45 else 100
    record["variation"] = tv
    best = 0
    levels = (8, 5, 3, 2)
    for edge in (140, 600):
        if edge == 600 and record["levels"][-1].get("accepted"):
            break
        for h, m in zip(
            levels,
            refine(src, views, levels=levels, steps=25, fixed=fixed, edge=edge, tv=tv),
            strict=True,
        ):
            trial = dict(spacing=h, edge=edge)
            record["levels"].append(trial)
            try:
                m, hist = fix(m, steps=4)
                p = dest / (f"level-{h}.glb" if edge == 140 else f"contour-{h}.glb")
                m.save(p)
                obj = Mesh.load(p)
                trial.update(checks=verify(obj, expected), repair=hist)
                gain = base - loss(obj, views, light)
                after = masks(obj, views)
                trial.update(
                    gain=gain.tolist(),
                    iou=[x["iou"] for x in after],
                    accepted=supported(gain, before, after),
                )
                if trial["accepted"] and gain.sum() > best:
                    best = gain.sum()
                    record["selected"] = p.name
            except ValueError as e:
                trial["reason"] = str(e)[:300]
    (dest / "decision.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(dest, record["selected"], flush=True)
    return dest / record["selected"] if record["selected"] else path

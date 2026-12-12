"""Optional planar refinement and approximate rectangular pocket reconstruction."""

import json

from body_build import verify
from edge_select import loss
from lamp import lights
from lod_repair import decimate, fix
from plane_cut import cut, polish, propose
from plane_fit import detect, planar
from warp_build import masks, supported
from warp_grid import refine

from viewsculpt import Mesh


def guess(p):
    # An occluded border can narrow by roughly depth times projected tilt.
    # A frontal view alone cannot establish the length of a vertical wall.
    slope, offset = p["slope"], p["offset"]
    occlusion = 0
    if abs(slope) > 0.1 and offset * slope > 0:
        occlusion = min(offset / slope, 1.5 * p["bevel"])
    d = 1.8 * p["bevel"]
    return min(16, round(d + occlusion) if occlusion else d)


def process(path, views, dest, expected, allow_cut=True):
    dest.mkdir(parents=True)
    m = Mesh.load(path)
    lighting = lights(m, views)
    target, patches = detect(m, views, lighting)
    record = dict(
        patches=len(patches),
        vertices=int((target != 0).any(1).sum()),
        trials=[],
        selected=None,
    )

    def finish():
        (dest / "decision.json").write_text(
            json.dumps(record, indent=2, allow_nan=False)
        )
        print(dest, record["selected"], flush=True)
        return dest / record["selected"] if record["selected"] else path

    if len(patches) < 3 or record["vertices"] < 300:
        return finish()
    base = loss(m, views, lighting)
    before = masks(m, views)

    def check(obj, label):
        if len(obj.faces) > 80000:
            obj = decimate(obj, 80000)
        obj, hist = fix(obj, steps=4)
        file = dest / (label + ".glb")
        obj.save(file)
        obj = Mesh.load(file)
        checks = verify(obj, expected)
        gain = base - loss(obj, views, lighting)
        after = masks(obj, views)
        ok = supported(gain, before, after)
        record["trials"].append(
            dict(
                label=label,
                checks=checks,
                repairs=hist,
                gain=gain.tolist(),
                iou=[b["iou"] for b in after],
                accepted=ok,
            )
        )
        if ok:
            record["selected"] = file.name
        return ok, obj

    for strength in (30000, 10000, 4000):
        label = "plane-" + str(strength)
        try:
            for obj in refine(
                m,
                views,
                levels=(5, 2.5, 1.5),
                steps=15,
                rate=0.08,
                edge=500,
                tv=100,
                constraint=planar(target, strength),
            ):
                pass
            ok, obj = check(obj, label)
            if ok:
                break
        except ValueError as e:
            record["trials"].append(dict(label=label, reason=str(e)[:180]))
    if record["selected"] is None or not allow_cut:
        return finish()
    # Require a wide, flat central region and evidence for both lateral edges.
    candidates = [
        (v, p)
        for v in views
        for p in propose(obj, v, lighting)
        if p["width"] * p["height"] >= 350 and p["bevel"] >= 3
    ]
    if len(candidates) != 1:
        return finish()
    view, p = candidates[0]
    depth = guess(p)
    record["pocket"] = dict(view=view.name, params=p, depth_prior=depth)
    try:
        param = dict(p, height=p["height"] + 0.25 * abs(p["offset"]))
        carved = cut(obj, view, param, depth, grid=True)
        if len(carved.faces) > 80000:
            carved = fix(decimate(carved, 80000))[0]
        if abs(p["slope"]) > 0.1:
            carved = polish(carved, views, p, view, steps=28, light=lighting)
        else:
            carved = polish(carved, views, p, view)
        check(carved, "recess")
    except ValueError as e:
        record["trials"].append(dict(label="recess", reason=str(e)[:180]))
    return finish()

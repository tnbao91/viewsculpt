"""Round-trip feature, mask and held-out geometry checks for shallow relief."""

import json
import sys
from pathlib import Path

import numpy as np
from detail81_hold import blind, fresh, hold, sealed
from detail81_hold import dst as previous
from link78_score import conflicts, samples, score, topology
from research_geometry import reconstruct
from solid80 import views
from solid80_cases import cases, names, root

from viewsculpt import Mesh

dst = Path("audit/rim82")
release = dst / "release"
spec = {
    t: v[0][5]
    for t, v in {**hold, **blind, **fresh, **sealed}.items()
    if v[1] == "Inset"
}
spec["Inset"] = cases["Inset"][5]


def folder(t):
    if t in spec:
        return (root if t == "Inset" else previous) / t
    return dst / t


def feature(m, yaw, pitch=0):
    from viewsculpt.round_profile import matrix

    local = Mesh(m.vertices @ matrix(*np.deg2rad([yaw, pitch])), m.faces)
    z = local.render("front", 192)[0]
    mask = np.isfinite(z)
    top = np.flatnonzero(mask.any(1))[0]
    end = (
        top + 10 + np.flatnonzero(mask[top + 10 :].sum(1) < mask.sum(1).max() * 0.4)[0]
    )
    wall = np.median(
        z[top + round(0.105 * (end - top)) : top + round(0.135 * (end - top)), 85:107]
    )
    y = (top + end) // 2
    floor = np.median(z[y - 5 : y + 5, 85:107])
    return float(wall - floor)


def run(t, version):
    path = folder(t)
    r = reconstruct(
        {name: path / (name + ".png") for name in names},
        size=192,
        aligned=True,
        model=None,
        check_surface=True,
        color=True,
    )
    r.save(dst / (t + version + ".glb"))
    profile = r.report.get("links", {}).get("profile") or {}
    print(t, version, profile.get("recess_depth"), flush=True)


def measure(t, yaw, pitch=0):
    gt = Mesh.load(folder(t) / "truth.glb")
    ref = list(samples(gt))[5:]
    rows = {"truth": feature(gt, yaw, pitch)}
    for label, path in [
        ("old", previous / (t + "new.glb") if t in spec else dst / (t + "old.glb")),
        ("new", dst / (t + "new.glb")),
    ]:
        obj = Mesh.load(path)
        assert not len(conflicts(obj.vertices, obj.faces)[0])
        typ = topology(obj.vertices, obj.faces)
        vals = [score(a, b) for (_, a), (_, b) in zip(ref, list(samples(obj))[5:])]
        rows[label] = {
            k: float(np.mean([v[k] for v in vals]))
            for k in ("depth_mae", "iou", "normal_deg")
        }
        rows[label].update(
            depth=feature(obj, yaw, pitch),
            topology=list(map(int, typ)),
            angles=[float(v["depth_mae"]) for v in vals],
            mask_errors=[
                int((v.mask ^ np.isfinite(obj.render(v.name, 192)[0])).sum())
                for v in views(folder(t))
            ],
        )
    print(
        t,
        [
            round(q, 3)
            for q in [
                rows["truth"],
                *[
                    rows[k][s]
                    for s in ("depth", "depth_mae", "normal_deg")
                    for k in ("old", "new")
                ],
            ]
        ],
        flush=True,
    )
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for t in sys.argv[2:] or spec:
            run(t, "new")
    else:
        (release / "pilot.json").write_text(
            json.dumps({t: measure(t, y) for t, y in spec.items()}, indent=2)
        )

"""Spatial diagnostic on exported meshes. Pixel coordinates refer to 192 square renders."""

import json
from pathlib import Path

import numpy as np
from link78_score import reference
from round87 import release
from scipy import ndimage as nd

from viewsculpt import Mesh

previous = Path("audit/sections86/release")


def measurements(m):
    front = m.render("front", 192)[0]
    top = m.render("top", 192)[0]
    return front[38:65, 45:148], top[83:130, 40:152]


def relief(m):
    t = m.render("top", 192)[0]
    y = np.arange(84, 112)
    x = 176 - y
    # Pixel-scale line drawn on the input, independent of the solver.
    return float(np.mean((t[y, x - 5] + t[y, x + 5]) / 2 - t[y, x]))


def high(v):
    return (v - nd.gaussian_filter(v, 2))[4:-4, 4:-4]


def compare(a, b):
    p, q = high(a), high(b)
    return dict(
        mae=float(abs(a - b).mean()),
        fine_mae=float(abs(p - q).mean()),
        fine_corr=float(np.corrcoef(p.ravel(), q.ravel())[0, 1]),
    )


out = {}
for name in ("SheenChair", "SheenChairYaw"):
    gt = Mesh.load(reference(name + "-base"))
    out[name] = {}
    for label, m in [
        ("reference", gt),
        ("86.1", Mesh.load(previous / (name + "-final.glb"))),
        ("87.3", Mesh.load(release / (name + "-final.glb"))),
    ]:
        row = {}
        if name == "SheenChair":
            row["recess"] = relief(m)
            for k, a, b in zip(("backrest", "seat"), measurements(gt), measurements(m)):
                assert np.isfinite(b).all() and np.isfinite(a).all()
                row[k] = compare(a, b)
        a, b = [np.isfinite(obj.render(45, 192)[0][130:157]) for obj in (gt, m)]
        row.update(extra=int((b & ~a).sum()), missing=int((a & ~b).sum()))
        out[name][label] = row
print(out)
(release / "local.json").write_text(json.dumps(out, indent=2))

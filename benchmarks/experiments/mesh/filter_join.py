"""Measure each proposed ridge on the reopened output with unchanged calibration."""

import json

import numpy as np
from body_build import verify
from curve_build import build, paths
from curve_validate import validate_images
from edge_select import loss
from filter_probe import root
from lamp import policy
from lamp_data import truth
from lod_repair import decimate, fix
from relief_probe import inputs
from relief_score import board
from signal_audit import detail

from viewsculpt import Mesh


def stats(m):
    region = [
        detail(m.render(a, 384), 384, a)
        for a in ["front", 18, -18, 37, -40, 52, -52, 63, -63]
    ]
    return np.round(
        [np.mean([r[k] for r in region]) for k in ["line_corr", "normal", "light"]], 3
    )


if __name__ == "__main__":
    m, v, light = inputs("otter", "drift", "candidate")
    mouth = json.loads((root / "seeds.json").read_text())["accepted"]
    upper = json.loads((root / "retry.json").read_text())[0]
    print("prior", stats(m), flush=True)
    models = {"Target": truth("otter"), "Prior": m}
    for label, rows in [
        ("mouth", mouth),
        ("upper", [upper]),
        ("both", [*mouth, upper]),
    ]:
        for c in [0.2, 0.0, 0.4]:
            try:
                out = build(m, paths(rows, 192), 192, c, 1.3)
                if len(out.faces) > 80000:
                    out = fix(decimate(out, 80000))[0]
                path = root / f"{label}-{c}.glb"
                out.save(path)
                new = Mesh.load(path)
                verify(new, 2)
                with policy(True):
                    g = validate_images(m, new, rows, v)
                gain = loss(m, v, light) - loss(new, v, light)
                print(
                    label, c, stats(new), gain.round(1), g.round(1).tolist(), flush=True
                )
                if c == 0.2:
                    models[label] = new
            except (ValueError, AssertionError) as e:
                print(label, c, str(e)[:100], flush=True)
    board(models, root / "join.png", (-5, 33, 44), (0, 38, -55))

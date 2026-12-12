"""Use one fixed bank on all inputs. Measure only fallback detections."""

import csv
from dataclasses import replace

import numpy as np
from edge49_review import save
from fillet53_inverse import undo
from fillet53_run import dst, images
from fillet53_stress import transform

from viewsculpt import Mesh, prepare
from viewsculpt.fillet import detect

rows = []
rng = np.random.default_rng(5330)
for r in csv.DictReader((dst / "stress.csv").open()):
    t = r["tag"]
    vs = prepare(images(t), 192, aligned=True)
    change = [replace(v, rgb=transform(v.rgb, r["kind"], rng)) for v in vs]
    if r["found"] != "none":
        continue
    m = Mesh.load(dst / f"{t}-before.glb")
    results = []
    for k in ["blur", "offset"]:
        test = [replace(v, rgb=undo(v.rgb, k)) for v in change]
        try:
            _, _, p = detect(m, test)
        except ValueError:
            continue
        results.append((p["view"], p["box"], p["assumed_depth"]))
    if results:
        print(t, r["kind"], results, flush=True)
    rows.append(
        dict(**r, recovered=results[0][0] if results else "none", estimates=results)
    )
save(dst / "blind.csv", rows)

"""Freeze a set of directions on a hemisphere. Include light fixed in world space."""

import json
import sys

import numpy as np
from light83 import Mesh, View, folder, prior, proposals, views
from parallax85 import release

from viewsculpt.round_profile import Raised, relief

holdout = len(sys.argv) > 2
rng = np.random.default_rng(93297)
directions = rng.uniform([0.1, 0], [0.99, np.pi * 2], (24, 2))
truth = {}
for k in ["pilot", "variants", "hold", "sealed"]:
    truth.update(json.loads((prior / (k + ".json")).read_text()))
results = {}
for t in truth:
    vs = views(folder(t))
    _, _, p, *_ = next(proposals([View(v.name, v.rgb * 0, v.mask) for v in vs]))
    m = Mesh.load(folder(t) / "truth.glb")
    nn = [m.render(v.name, 192)[1] for v in vs]
    results[t] = {}
    for space in ["camera", "world"]:
        depths = []
        for i in range(24):
            z = 0.15 + 0.82 * (i + 0.5) / 24
            x = i * np.pi * (3 - np.sqrt(5)) + 0.37
            if holdout:
                z, x = directions[i]
            light = np.array(
                [np.sqrt(1 - z * z) * np.cos(x), np.sqrt(1 - z * z) * np.sin(x), z]
            )
            images = []
            for v, n in zip(vs, nn):
                direction = v.R @ light if space == "world" else light
                rgb = (0.28 + 0.72 * np.clip(n @ direction, 0, 1))[..., None] * [
                    124,
                    203,
                    96,
                ]
                if holdout:
                    rgb = (0.4 + 0.6 * np.clip(n @ direction, 0, 1))[..., None] * [
                        149,
                        98,
                        192,
                    ]
                images.append(View(v.name, rgb.astype("uint8"), v.mask))
            q = relief(p, images)
            depths.append(
                None
                if q is None
                else float(2 * q[1][2] - 2) * (-1 if isinstance(q, Raised) else 1)
            )
        results[t][space] = depths
for space in ["camera", "world"]:
    cavities = [
        (v, truth[t]["truth"])
        for t, r in results.items()
        if truth[t]["truth"] > 2
        for v in r[space]
    ]
    control = [
        v for t, r in results.items() if abs(truth[t]["truth"]) <= 2 for v in r[space]
    ]
    err = np.array([abs(v - d) for v, d in cavities if v is not None])
    print(
        space,
        len(cavities),
        len(err),
        round(err.mean(), 3),
        round(err.max(), 3),
        sum(err <= 2),
        len(control),
        sum(v is not None for v in control),
        flush=True,
    )
(
    release / (sys.argv[1] + ("_holdout.json" if holdout else "_transfer.json"))
).write_text(json.dumps(results, indent=2))

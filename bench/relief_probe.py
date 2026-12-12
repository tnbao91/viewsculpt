import json

import numpy as np
from lamp import lights, policy
from lamp_data import names, root
from part_evidence import evidence
from part_fit import depth, detect, fit, plausible, refine

from viewsculpt import Mesh, prepare

dest = root.parent / "relief"


def inputs(tag="cub", mode="side", step="edge"):
    d = (dest if mode == "fresh" else root) / mode / tag
    out = d / ("rotated" if mode == "world" else "auto")
    m = Mesh.load(out / (step + ".glb"))
    v = prepare({k: d / (k + ".png") for k in names}, 192, aligned=True)
    lighting = json.loads((out / "run.json").read_text())["lighting"]
    with policy(lighting["separate"], lighting.get("world_axis")):
        light = lights(m, v)
    return m, v, light


if __name__ == "__main__":
    m, v, lighting = inputs()
    renders = [m.render(x.name, 192)[0] for x in v]
    im = v[0].rgb.mean(2)
    a = lighting["front"]
    peaks = detect(im, v[0].mask, a)
    print("light", a, "count", len(peaks))
    for peak in peaks:
        _, x, y, *_ = peak
        if not (68 < x < 133 and 42 < y < 91):
            continue
        s, p, err, g = fit(im, peak, a)
        print(
            "peak",
            peak.round(1),
            "->",
            p.round(1),
            np.round([s, err, g], 2),
            plausible(p, 192),
        )
        info = depth(p, v, renders, lighting)
        if info:
            z0, z, score, *_ = info
            q = refine(p, z, v, renders, lighting)
            print(
                "z",
                np.round([z0, z], 1),
                score.sum(0).round(1),
                "q",
                q.round(1),
                "views",
                [
                    (k, np.round(row, 2))
                    for k, *row in evidence(q, v, renders, lighting)
                ],
            )

"""Run a colored relief and painted stripe through the shading-preserving trial."""

import os
from dataclasses import replace

from freeform import review, samples, verify
from groove_cases import out
from groove_detect import Mesh, current
from groove_paint import neutralize
from research_geometry import reconstruct
from research_maps import predict

from audit import plot

for tag in ["paint", "panel"]:
    ref, views, _, m = current(tag)
    if tag == "panel":
        v = next(v for v in views if v.name == "back")
        rgb = v.rgb.copy()
        rgb[55:130, 113:131] = rgb[55:130, 113:131] * [1, 0.5, 0.25]
        views = [replace(k, rgb=rgb) if k.name == "back" else k for k in views]
    models = {"Reference": ref}
    for label in ["Raw", "Preserved"]:
        if label == "Raw" and tag == "paint":
            obj = m
        else:
            vs = [
                neutralize(v, True) if label == "Preserved" else replace(v)
                for v in views
            ]
            for v in vs:
                predict(v, os.environ["VIEWSCULPT_MODEL"])
            result = reconstruct(vs, aligned=True, size=192, fusion="clay")
            obj = Mesh.load(result.save(out / f"{label}-{tag}.glb"))
        print(
            tag, label, verify(obj, None), review(obj, dict(samples(ref))), flush=True
        )
        models[label] = obj
    plot(
        "relief19/release/tint-" + tag + ".png",
        models,
        ["front", "back", 37, 125],
        True,
    )

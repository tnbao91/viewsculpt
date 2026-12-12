"""Audit rejected candidates without changing the exported meshes."""

import sys

import numpy as np
from hidden_score import distances, probes
from tilt_case import pics
from tilt_region import Mesh, dst, levels, model, setup

from viewsculpt import imprint
from viewsculpt.images import prepare

for tag in sys.argv[1:]:
    m = Mesh.load(dst / f"{tag}-before.glb")
    gt = model(tag)
    vs = prepare(pics(tag, gt), 192, aligned=True)
    f = imprint.solve(m, vs)
    print(tag, "parameters", f[3].round(3), "photo MAE", round(f[5], 3))
    cx, cz, angle, r = setup(tag)
    p = probes(gt, 91671, 100000)[0]
    theta = np.arctan2(p[:, 2] - cz, p[:, 0] - cx) - np.deg2rad(angle)
    p = p[(np.cos(theta) > 0.98) & (abs(p[:, 1] * 96 - levels[tag]) < 12)]
    print("baseline", distances(m, p).mean())
    for span in [(2.4, 1.3), (1.6, 1.6), (2.4, 2.4)]:
        try:
            b = imprint.patch(m, vs, f, span)

            def masks(obj):
                return np.array(
                    [
                        np.count_nonzero(
                            np.isfinite(obj.render(v.name, 192)[0]) ^ v.mask
                        )
                        for v in vs
                    ]
                )

            print(
                span,
                "geometry",
                distances(b, p).mean(),
                "mask delta",
                masks(b) - masks(m),
            )
            print(imprint.evaluate(m, vs, f, span)[1])
        except ValueError as exc:
            print(span, exc)

"""Check side-calibrated light consistency against both meshes."""

import sys

import numpy as np
from meridian_check import case, meridian

from viewsculpt import basin

for tag in sys.argv[1:]:
    o, m, vs = case(tag)
    try:
        b, report = basin.solve(m, vs)
        print(tag, report)
    except ValueError as e:
        print(tag, e)
        continue
    try:
        top, cx, cy, outer, rim, lit, dark = meridian.calibrate(vs)
    except ValueError:
        top, cx, cy, outer, rim, lit, dark = meridian.cylinder(vs)
    y, x = np.indices(top.mask.shape)
    ok = np.hypot(x - cx, y - cy) < outer * 0.90
    for item in (m, b, o):
        z, N = item.render("top", 192)
        intensity = np.maximum(N @ lit[:3] + lit[3], N @ dark[:3] + dark[3])
        err = abs(intensity - top.rgb.mean(2))
        print(np.round([np.minimum(20, err[ok]).mean(), (err[ok] > 20).mean()], 4))

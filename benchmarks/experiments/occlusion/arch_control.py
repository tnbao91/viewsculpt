"""Isolate the gain from a second photo fit without the geometric prior."""

import sys

import numpy as np
from arch_cases import case, folder
from body_probe import grid
from freeform import review, samples
from pigment_legs import parts

from viewsculpt.clay import measure, relight

for tag in sys.argv[1:]:
    ref, vs, m = case(tag)
    obj, info = relight(m, vs, measure(m, vs))
    obj.save(folder / f"control-{tag}.glb")
    a, b = [grid(o, 192, 0, 192) for o in (ref, obj)]
    ys = [j for j, x in enumerate(a) if len(parts(x)) >= 4 and j >= 96]
    print(
        tag,
        info["accepted"],
        round(measure(obj, vs)),
        np.round(review(obj, dict(samples(ref))), 5),
        np.mean([(a[j] & b[j]).sum() / (a[j] | b[j]).sum() for j in ys]),
        flush=True,
    )

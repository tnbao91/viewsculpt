import sys

import numpy as np
from detail_distance import errors
from freeform import review, samples, verify
from groove_detect import current
from pigment_inside import proposal

from viewsculpt.clay import measure

for tag in sys.argv[1:]:
    ref, vs, _, m = current(tag)
    refs = dict(samples(ref))
    obj, n = proposal(m, 2)
    verify(obj, None)

    def metrics(mesh):
        a = review(mesh, refs)
        d = np.mean(np.r_[errors(mesh, ref), errors(ref, mesh)])
        return np.r_[a[:3], d, measure(mesh, vs)]

    a, b = metrics(m), metrics(obj)
    print(
        tag, n, "diff: iou depth normal distance loss", np.round(b - a, 5), flush=True
    )

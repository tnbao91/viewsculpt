"""Check lower width thresholds for small ridges without changing the shipped estimator."""

import inspect
import sys

import hidden_review
import numpy as np
from freeform import review
from hidden_review import Mesh, baseline, distances, names, probes, samples, target
from inner_report import dst

from viewsculpt import inner
from viewsculpt.images import View

hidden_review.dst = dst
scope = vars(inner).copy()
exec(inspect.getsource(inner.protect_widths).replace("bump > 2", "bump > 0"), scope)
inner.protect_widths = scope["protect_widths"]
for tag in sys.argv[1:]:
    ref = target(tag)
    refs = dict(samples(ref))
    a = Mesh.load(baseline(tag))
    b, info = inner.refine(a, [View(k, None, np.isfinite(refs[k][0])) for k in names])
    p, s = probes(ref, 1729)
    d = distances(b, p[~s])
    print(
        tag,
        info["moved"],
        d.mean().round(6),
        np.percentile(d, 95).round(6),
        review(b, refs)[:3].round(6),
        flush=True,
    )

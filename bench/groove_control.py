"""Repeat exactly the post-fit without rebuilding any slots."""

from freeform import review, samples, verify
from groove_detect import current

from viewsculpt.clay import measure, relight
from viewsculpt.detail import refine_detail

for tag in ["panel", "turned", "steps", "ramp"]:
    ref, vs, _, obj = current(tag)
    before = measure(obj, vs)
    for fn in [refine_detail, relight, refine_detail]:
        obj, _ = fn(obj, vs, measure(obj, vs))
    print(
        tag,
        before,
        measure(obj, vs),
        verify(obj, None),
        review(obj, dict(samples(ref))),
        flush=True,
    )

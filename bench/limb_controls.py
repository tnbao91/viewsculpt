"""Run only the new proposal gate on 20 existing cases, using actual predictions."""

import os

from freeform import inputs, reference
from topo_probe import inputs as control
from track_cases import shape

import viewsculpt
from viewsculpt.limbs import route

print(viewsculpt.__file__)
for tag in "horse horse-up spot armadillo igea max-planck cow loop otter seal bone bunny panel closed trio turn sprout side bend slab original fork".split():
    if tag in ["cow", "loop", "otter", "seal", "bone", "bunny", "panel", "closed"]:
        vs = control(tag)
        for v in vs:
            viewsculpt.predict(v, os.environ["VIEWSCULPT_MODEL"])
    else:
        vs = list(
            inputs(
                shape(tag)
                if tag
                in [
                    "trio",
                    "turn",
                    "sprout",
                    "side",
                    "bend",
                    "slab",
                    "original",
                    "fork",
                ]
                else reference(tag)
            ).values()
        )
    print(tag, route(vs), flush=True)

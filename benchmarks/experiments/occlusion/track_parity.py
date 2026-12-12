"""Detect a change to the new initial mesh or routing without recycling metrics."""

import hashlib
import sys

from topo_probe import inputs as control
from track_cases import extra, inputs, shape

import viewsculpt
from viewsculpt.branches import proposal
from viewsculpt.tracks import construct_tracks

assert f"/{sys.argv[1]}/isolate/" in viewsculpt.__file__
for tag in ["trio", "original", "side", "turn", "fork", *extra]:
    views = list(inputs(shape(tag)).values())
    v, f, _ = construct_tracks(views, 192)
    print(tag, hashlib.sha256(v.tobytes() + f.tobytes()).hexdigest(), flush=True)
for tag in "bunny closed cow bone loop otter seal panel".split():
    print(tag, proposal(control(tag)), flush=True)

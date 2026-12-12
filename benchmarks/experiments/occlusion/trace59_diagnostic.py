"""Inspect proposals rejected by selector. Excluded from shipped measurements."""

import os
import sys

import numpy as np
from research_maps import predict
from trace59_blind import edge49_batch, images, out, score

from viewsculpt import Mesh, prepare
from viewsculpt.contour import errors, project
from viewsculpt.legtrace import detect, profiles, runs, solve
from viewsculpt.multiview import topology
from viewsculpt.refine import refine
from viewsculpt.support import construct_support
from viewsculpt.surface import guard

edge49_batch.install()
score.root = out
for tag in sys.argv[1:]:
    vs = prepare(images(tag), 256, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    plan = detect(vs)
    if plan is None:
        data, top = profiles(vs)
        for j in range(40, 150, 20):
            print(
                j,
                [runs(m[j]).tolist() for m, _ in data],
                np.round(solve(data, j)).tolist(),
                flush=True,
            )
        plan = data, top, dict(swap=False)
    v, f = construct_support(vs, 256, coverage=True, trace=plan)
    print(tag, topology(v, f), flush=True)
    pos, hist = refine(v, f, vs, 4, 1.0)
    pos, rep = guard(v / 128, pos / 128, f)
    m = Mesh(pos, f)
    for i in range(2):
        m = project(m, vs, steps=4, passes=6)
        print(tag, [int(x.sum()) for x in errors(m, vs)], flush=True)
        m.save(out / tag / f"probe{i}.glb")
        score.audit(tag, f"probe{i}")

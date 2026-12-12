"""Measure axis selection independently of the shipped selector."""

import os
import sys

from research_maps import predict
from trace60_unseen import cases, edge49_batch, images, out, score

from viewsculpt import Mesh, prepare
from viewsculpt.contour import errors, project
from viewsculpt.legtrace import profiles
from viewsculpt.multiview import topology
from viewsculpt.refine import refine
from viewsculpt.support import construct_support
from viewsculpt.surface import guard

edge49_batch.install()
score.root = out
for t in list(cases)[int(sys.argv[1]) :: 2]:
    tag = "test-" + t
    vs = prepare(images(tag), 192, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    data, top = profiles(vs)
    for swap in [False, True]:
        mode = "axisZ" if swap else "axisX"
        info = dict(swap=swap, fragmented=True)
        plan = (data[::-1], top.T, info) if swap else (data, top, info)
        try:
            v, f = construct_support(vs, 192, coverage=True, trace=plan)
            parts, handles = topology(v, f)
            if parts != 1:
                print(tag, mode, parts, handles, flush=True)
                continue
            x, h = refine(v, f, vs, 4, 1)
            x, rep = guard(v / 96, x / 96, f)
            m = project(Mesh(x, f), vs, steps=4, passes=6)
            print(tag, mode, info, [int(b.sum()) for b in errors(m, vs)], flush=True)
            m.save(out / tag / f"{mode}.glb")
            score.audit(tag, mode)
        except ValueError as exc:
            print(tag, mode, exc, flush=True)

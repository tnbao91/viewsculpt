"""Raw branch geometry before Clay, with or without the top depth cue."""

import numpy as np
import trimesh
from filter_trial import review
from track_cases import Mesh, inputs, shape
from transfer_review import samples

from audit import plot
from viewsculpt.tracks import construct_tracks

for tag in ["original", "trio", "side"]:
    ref = shape(tag)
    refs = dict(samples(ref))
    vs = inputs(ref)
    top = vs["top"]
    old = top.depth
    models = {"Reference": ref}
    for label, depth in [("Constant depth", np.zeros_like(old)), ("MoGe depth", old)]:
        top.depth = depth
        try:
            v, f, report = construct_tracks(list(vs.values()), 192)
            m = Mesh(v / 96, f)
            t = trimesh.Trimesh(v, f, process=False)
            print(tag, label, t.body_count, t.euler_number, review(m, refs), flush=True)
            models[label] = m
        except ValueError as e:
            print(tag, label, str(e), flush=True)
    plot(f"tracks/release/{tag}-pairing.png", models, ["top", 37, 125], True)

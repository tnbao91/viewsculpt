"""Probe contour correction after fitting normals."""

import sys

import numpy as np
from arch_cases import case, folder
from arch_fixture import pics
from freeform import Mesh, review, samples
from hermite_cases import fixture, out

from viewsculpt import prepare
from viewsculpt.clay import measure
from viewsculpt.clay_math import boundary, distance, fragments
from viewsculpt.detail import diffuse, diffusion
from viewsculpt.surface import guard


def run(tag):
    if tag in ["pig", "flat", "lean"]:
        ref = fixture(tag)
        vs = prepare(pics(ref), 192, aligned=True)
    else:
        ref, vs, _ = case(tag)
    src = folder if tag in ["round", "tortoise", "beam"] else out
    base = Mesh.load(src / f"hermite-{tag}.glb")
    refs = dict(samples(ref))

    def check(obj, stage):
        err = [
            int(
                np.count_nonzero(np.isfinite(obj.render(view.name, 192)[0]) ^ view.mask)
            )
            for view in vs
        ]
        print(
            tag,
            stage,
            err,
            sum(err),
            round(measure(obj, vs)),
            np.round(review(obj, refs)[:3], 6),
            flush=True,
        )

    check(base, "base")
    for passes, step in [(12, 0.8), (32, 2), (72, 3)]:
        v = base.vertices * 96
        f = base.faces
        kernel = diffusion(v, f)
        for it in range(5):
            g = np.zeros_like(v)
            for view in vs:
                ids, bary, _ = fragments(v @ view.R.T, f, 192)
                g += boundary(ids, bary, f, distance(view.mask), len(v)) @ view.R
            g = diffuse(kernel, g, passes)
            v -= step * g
            if it in (0, 2, 4):
                positions, stats = guard(base.vertices, v / 96, f)
                check(Mesh(positions, f), (passes, it))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)

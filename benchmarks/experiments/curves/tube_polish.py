import sys

import numpy as np
from tube_cases import pics, plot, ref, review, samples, tags, verify
from tube_trial import tube

from viewsculpt import Mesh, prepare
from viewsculpt.clay import measure, select
from viewsculpt.normal_fit import refine


def run(tag):
    obj = ref(tag)
    vs = prepare(pics(obj), 192, aligned=True)
    refs = dict(samples(obj))

    def check(key, m):
        z = measure(m, vs)
        masks = [np.isfinite(m.render(v.name, 192)[0]) for v in vs]
        err = [int((mask ^ v.mask).sum()) for mask, v in zip(masks, vs, strict=True)]
        print(
            tag,
            key,
            round(z),
            err,
            verify(m, None)["euler"],
            review(m, refs).round(4),
            flush=True,
        )
        return z

    try:
        trials = []
        for h in [2, 5]:
            m, s = tube(vs, h)
            trials.append((check(str(h), m), m))
        best, m = min(trials, key=lambda x: x[0])
        fit, stats = refine(m, vs)
        check("normal", fit)
        clay = Mesh(select(m, vs)[0], m.faces)
        check("clay", clay)
        combo, stats = refine(clay, vs)
        check("combo", combo)
        plot(
            f"tubes/polish-{tag}.png",
            {"Reference": obj, "Seed": m, "Normals": fit, "Clay": clay, "Both": combo},
            ["front", "top", 37, -45],
            True,
        )
    except ValueError as e:
        print(tag, e, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)

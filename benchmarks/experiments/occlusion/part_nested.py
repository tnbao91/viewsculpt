import json

import numpy as np
from part_fit import nested
from part_report import (
    Mesh,
    blank,
    dest,
    issues,
    join,
    plot,
    score,
    summarize,
    target,
    validate,
)
from part_trial import light, src, views


def main(recess=False):
    ps = np.array(json.loads((dest / "parts.json").read_text()))
    extra = [q for p in ps if (q := nested(p, views[0], light)) is not None]
    print(np.array(extra).round(2), flush=True)
    gt = target()[0]
    models = {"Reference": gt, "Previous": src}
    for scale in [0.45, 0.18, -0.1] if recess else [1.07, 1.15, 1.25]:
        base = (
            blank(src, ps, 192, 1.24, scale) if recess else blank(src, ps, 192, scale)
        )
        name = f"recess-{scale}" if recess else f"nested-{scale}"
        path = dest / f"{name}.glb"
        join(base, [*ps, *extra], 192).save(path)
        m = Mesh.load(path)
        validate(m, 2)
        print(
            name, len(m.faces), issues(m)[1], score(m, gt), summarize(m, gt), flush=True
        )
        models[name] = m
        plot(
            "parts/recess.png" if recess else "parts/nested.png",
            {
                k: Mesh((o.vertices - np.array([-0.065, 0.375, 0])) * 1.67, o.faces)
                for k, o in models.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    import sys

    main("--recess" in sys.argv)

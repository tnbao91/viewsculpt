import sys

import numpy as np
from fusion_report import summarize
from inverse_refine import stages
from inverse_trial import dest
from lod_repair import decimate, fix, issues, validate
from model_audit import OUT, ROOT, names
from signal_audit import detail, target

from audit import plot
from viewsculpt import Mesh, prepare


def run(count, mode="pass"):
    opts = dict(
        tension=4.0 if mode == "firm" else 1.0,
        grazing=mode in ["trust", "both"],
        pooled=mode in ["pooled", "both"],
    )
    truth = target()[0]
    views = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 384, aligned=True)
    models = {
        "Reference": truth,
        "Rounded": Mesh.load(ROOT / "audit/lod/rounded-1100.glb"),
    }
    for i, m in enumerate(
        stages(
            Mesh.load(ROOT / "audit/weighted/trial/weighted-support.glb"),
            views,
            count,
            **opts,
        )
    ):
        key = f"{mode}-{count}-{i}"
        if len(m.faces) > 80000:
            m = fix(decimate(m, 80000))[0]
        out = dest / (key + ".glb")
        m.save(out)
        obj = Mesh.load(out)
        validate(obj, 2)
        assert not issues(obj)[0].size
        print(
            key,
            summarize(obj, truth),
            [
                detail(obj.render(a, 384), 384, a)["line_corr"]
                for a in ["front", 37, -40]
            ],
            flush=True,
        )
        models[key] = obj
        plot(
            f"inverse/{mode}-{count}.png",
            {
                k: Mesh((o.vertices - np.array([-0.065, 0.375, 0])) * 1.67, o.faces)
                for k, o in models.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    run(int(sys.argv[1]), *sys.argv[2:])

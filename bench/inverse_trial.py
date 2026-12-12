import sys

import numpy as np
from fusion_report import summarize
from inverse import optimize
from lod_repair import fix, issues, validate
from model_audit import OUT, ROOT, names
from signal_audit import detail, target

from audit import plot
from viewsculpt import Mesh, prepare

dest = ROOT / "audit/inverse"
dest.mkdir(exist_ok=True)


def run(mode):
    src = Mesh.load(ROOT / "audit/lod/rounded-1100.glb")
    truth = target()[0]
    models = {"Truth": truth, "Rounded": src}
    views = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 384, aligned=True)
    for method in mode:
        vs = views[:1] if method == "front" else views
        obj = optimize(
            src,
            vs,
            steps=40,
            radius=12 if method == "wide" else 5,
            rate=0.32 if method == "wide" else 0.21,
            tether=0.012 if method == "weak" else 0.045,
            normal_only=method == "normal",
        )
        obj, h = fix(obj)
        file = dest / f"{method}.glb"
        obj.save(file)
        obj = Mesh.load(file)
        validate(obj, 2)
        assert not issues(obj)[0].size
        print(
            method,
            h,
            summarize(obj, truth),
            [
                detail(obj.render(a, 384), 384, a)["line_corr"]
                for a in ["front", 37, -40]
            ],
            flush=True,
        )
        models[method] = obj
        plot(
            "inverse/check.png",
            {
                k: Mesh((o.vertices - np.array([-0.065, 0.375, 0])) * 1.67, o.faces)
                for k, o in models.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    run(sys.argv[1:] or ["all", "wide", "normal", "weak", "front"])

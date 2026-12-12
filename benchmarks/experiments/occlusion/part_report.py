import json

import numpy as np
from fusion_report import summarize
from inverse_report import eyes
from lod_repair import issues, validate
from model_audit import ROOT
from part_build import blank, infer, join
from part_trial import src, views
from signal_audit import target

from audit import plot
from viewsculpt import Mesh

dest = ROOT / "audit/parts"


def score(m, gt):
    eye = eyes(gt)
    out = []
    for a in ["front", 37, -40, 52, -52]:
        z, n = gt.render(a, 384)
        zz, nn = m.render(a, 384)
        mask = (
            np.isclose(eye.render(a, 384)[0], z, atol=1e-4, rtol=0)
            & np.isfinite(z)
            & np.isfinite(zz)
        )
        out.append(
            np.degrees(np.arccos(np.clip((nn[mask] * n[mask]).sum(1), -1, 1))).mean()
        )
    return np.round(out, 2)


def main():
    gt = target()[0]
    ps = infer(src, views)
    (dest / "parts.json").write_text(json.dumps(np.array(ps).tolist(), indent=2))
    models = {"Target": gt, "Prior": src}
    print("Prior", score(src, gt), flush=True)
    for scale in [1.10, 1.24, 1.38]:
        base = blank(src, ps, 192, scale)
        m = join(base, ps, 192)
        name = f"fit-{scale}"
        m.save(dest / f"{name}.glb")
        m = Mesh.load(dest / f"{name}.glb")
        try:
            validate(m, 2)
        except ValueError as e:
            print(name, e, flush=True)
        print(name, issues(m)[1], score(m, gt), summarize(m, gt), flush=True)
        models[name] = m
        plot(
            "parts/cylinder.png",
            {
                k: Mesh((o.vertices - np.array([-0.065, 0.375, 0])) * 1.67, o.faces)
                for k, o in models.items()
            },
            ["front", 37, -40],
        )


if __name__ == "__main__":
    main()

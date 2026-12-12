import sys

import numpy as np
from body_build import verify
from edge49_case import Mesh, dst, model, names
from rim50_read import read, root
from transfer_review import samples

from viewsculpt.metrics import score
from viewsculpt.recess import refine


def run(t):
    vs = read(t)
    m = Mesh.load(root / t / "before.glb" if (root / t).exists() else dst / f"{t}.glb")
    print(t, flush=True)
    try:
        x, p = refine(m, vs)
    except ValueError as e:
        print(e, flush=True)
        return
    print(p, flush=True)
    print(verify(x, None), flush=True)
    x.save(root / f"{t}-rounded.glb")
    gt = Mesh.load(root / t / "truth.glb") if (root / t).exists() else model(t)
    data = dict(samples(gt))
    for b in [m, x]:
        vals = [score(data[k], pair) for k, pair in samples(b) if k not in names]
        print(
            np.round(
                [
                    np.mean([r[k] for r in vals])
                    for k in ["depth_mae", "normal_deg", "iou"]
                ],
                5,
            ),
            flush=True,
        )


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)

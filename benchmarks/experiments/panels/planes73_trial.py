import sys

import numpy as np
from planes73_cases import Mesh, c, flat, root, tags
from transfer_review import samples

from viewsculpt.metrics import score
from viewsculpt.planar import planes


def measure(ref, m):
    return np.mean(
        [
            [s["xor"], s["depth_mae"], s["normal_deg"]]
            for s in [
                dict(
                    xor=np.count_nonzero(np.isfinite(a[0]) ^ np.isfinite(b[0])),
                    **score(a, b),
                )
                for (_, a), (_, b) in zip(
                    list(samples(flat(ref)))[5:], list(samples(flat(m)))[5:]
                )
            ]
        ],
        0,
    )


if __name__ == "__main__":
    for t in sys.argv[1:] or tags:
        d = root / t
        m = Mesh.load(d / "standard.glb")
        ref = Mesh.load(d / "truth.glb")
        vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
        b, info = planes(m, vs)
        print(t, len(info), flush=True)
        if info:
            b.save(d / "trial.glb")
            print(measure(ref, m).round(3), measure(ref, b).round(3), flush=True)

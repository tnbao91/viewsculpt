import os
import sys

import numpy as np
from limb58_slices import section
from research_maps import predict
from scipy import ndimage as nd
from trace59_blind import edge49_batch, images, out

from viewsculpt import Mesh, prepare
from viewsculpt.legtrace import detect, profiles, runs, solve

edge49_batch.install()
for t in sys.argv[1:]:
    vs = prepare(images(t), 256, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    p = detect(vs)
    data, top = profiles(vs)
    print(t, p[2] if p else None)
    gt = Mesh.load(out / t / "truth.glb")
    for j in [70, 94, 124]:
        mask = section(gt, 256, 255 - j)
        lab, n = nd.label(mask)
        print(
            j,
            "truth",
            np.round(nd.center_of_mass(mask, lab, range(1, n + 1)))
            .astype(int)[:, ::-1]
            .tolist(),
        )
        for a in (data, data[::-1]):
            m, d = a[0]
            print(
                [
                    (
                        int((start + r) / 2),
                        int(r - start),
                        np.median(d[:, j, start:r], axis=1)
                        .round()
                        .astype(int)
                        .tolist(),
                    )
                    for start, r in runs(m[j])
                ],
                np.round(solve(a, j)).astype(int).tolist(),
            )

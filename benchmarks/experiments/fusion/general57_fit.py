import os

import numpy as np
from general57 import Mesh, edge49_batch, images, root, tags
from research_maps import predict
from scipy.ndimage import binary_erosion

from viewsculpt import prepare

edge49_batch.install()
for t in tags:
    vs = prepare(images(t), 192, aligned=True)
    m = [Mesh.load(root / t / f"{k}.glb") for k in ("standard", "adaptive")]
    vals = []
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
        ms = [a.render(v.name, 192) for a in m]
        mask = binary_erosion(
            v.mask & np.isfinite(ms[0][0]) & np.isfinite(ms[1][0]), iterations=4
        )
        nz = [
            np.mean(np.arccos(np.clip((n[mask] * v.normal[mask]).sum(1), -1, 1)))
            for z, n in ms
        ]
        dz = [
            np.median(abs((z - v.depth)[mask] - np.median((z - v.depth)[mask])))
            for z, n in ms
        ]
        vals.append([nz[1] / nz[0], dz[1] / dz[0]])
    print(t, np.round(np.array(vals).T.flatten(), 2))

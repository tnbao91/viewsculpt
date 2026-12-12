import os

import numpy as np
from body_probe import grid
from occ_cross import Mesh, crossed, names, photo, root
from research_maps import predict

from viewsculpt import prepare

dest = root.parent / "sweep"


def inputs(gt):
    vs = prepare({k: photo(*gt.render(k, 192)) for k in names}, 192, aligned=True)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    return {v.name: v for v in vs}


def runs(m):
    return np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)


if __name__ == "__main__":
    ref = crossed()
    vs = inputs(ref)
    m = Mesh.load(root.parent / "occlusion/release/occlusion-cross.glb")
    t, b = [grid(k, 192, 0, 192) for k in (ref, m)]
    for y in [
        20,
        31,
        45,
        60,
        75,
        90,
        100,
        110,
        116,
        118,
        120,
        122,
        124,
        128,
        132,
        136,
        140,
    ]:
        a = vs["left"]
        p = vs["right"]
        print(
            y, runs(vs["front"].mask[y]).flatten(), runs(a.mask[y]).flatten(), end=" "
        )
        for start, stop in runs(a.mask[y]):
            z = (start + stop) // 2
            print(
                [
                    int(v.depth[y, i] - np.median(v.depth[v.mask]))
                    for v, i in [(a, z), (p, 191 - z)]
                ],
                *[runs(k[y, :, z]).flatten() for k in [t, b]],
                end=" ",
            )
        print()

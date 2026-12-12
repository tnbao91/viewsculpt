"""Evaluate additional controls near reliable silhouettes."""

import numpy as np
from body_build import verify
from edge_select import loss
from filter_trial import review
from lamp import lights, policy
from lamp_data import truth
from lod_repair import fix
from scipy import ndimage as nd
from transfer_review import samples
from warp_batch import names, out, source
from warp_build import masks, pins, read, supported
from warp_grid import refine

from viewsculpt import Mesh, prepare


def boundary(m, views, width=1.6):
    fixed = np.zeros(len(m.vertices), bool)
    for v in views:
        xyz = m.vertices @ v.R.T * 96
        xy = xyz[:, :2] * [1, -1] + 95.5
        d = nd.distance_transform_edt(v.mask)
        fixed |= nd.map_coordinates(d, xy.T[::-1], order=1) < width
    return fixed


if __name__ == "__main__":
    import sys

    tag = sys.argv[1]
    base, src, rel, path = source("drift/" + tag)
    info = read(src / "run.json")["lighting"]
    views = prepare({k: base / (k + ".png") for k in names}, 192, aligned=True)
    m = Mesh.load(path)
    fixed = pins(m, src, rel)
    refs = dict(samples(truth(tag)))
    print("base", review(m, refs), flush=True)
    before = masks(m, views)
    with policy(info["separate"], info.get("world_axis")):
        light = lights(m, views)
        initial = loss(m, views, light)
        for edge, width in [(140, 1.6), (600, 0), (140, 3.2)]:
            pin = fixed | boundary(m, views, width)
            for j, obj in enumerate(
                refine(m, views, levels=(8, 5, 3, 2), steps=25, edge=edge, fixed=pin)
            ):
                key = f"{tag}-{edge}-{width}-{j}"
                try:
                    obj = fix(obj, steps=4)[0]
                    path = out.parent / (key + ".glb")
                    obj.save(path)
                    obj = Mesh.load(path)
                    verify(obj, None)
                except ValueError:
                    continue
                gain = initial - loss(obj, views, light)
                after = masks(obj, views)
                print(
                    key,
                    supported(gain, before, after),
                    round(gain.sum()),
                    round(after[-1]["iou"], 5),
                    review(obj, refs).round(5),
                    flush=True,
                )

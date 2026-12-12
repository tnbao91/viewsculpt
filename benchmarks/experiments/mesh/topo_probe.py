"""Study level-set stability on cached observations before any vertex refinement."""

import os
import sys

import numpy as np
from fixtures import OUT
from organic_data import Mesh, names, photo, root
from research_maps import predict
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt import prepare, support

dest = root.parent / "topology"


def inputs(tag):
    folder = root / tag
    if (folder / "front.png").exists():
        images = {k: folder / (k + ".png") for k in names}
        order = ["front", "left", "right", "back", "top"]
    else:
        m = Mesh.load(OUT / tag / "truth.glb")
        images = {k: photo(*m.render(k, 192)) for k in names}
        order = names
    return prepare({k: images[k] for k in order}, 192, aligned=True)


def field(tag):
    cache = dest / (tag + ".npy")
    if cache.exists():
        return np.load(cache)
    vs = inputs(tag)
    for v in vs:
        predict(v, os.environ["VIEWSCULPT_MODEL"])
    import unittest.mock

    with unittest.mock.patch.object(
        support, "marching_cubes", wraps=marching_cubes
    ) as run:
        support.construct_support(vs, 192)
        a = run.call_args.args[0]
    np.save(cache, a)
    return a


def euler(a):
    v, f, *_ = marching_cubes(a, 0, allow_degenerate=False)
    return len(v) - len(f) // 2


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        a = field(tag)
        print(
            tag,
            "euler",
            euler(a),
            "light blur",
            [(s, euler(nd.gaussian_filter(a, s))) for s in [0.5, 0.8, 1.0, 1.5, 2.0]],
            "offset",
            [(s, euler(a + s)) for s in (-0.5, -0.25, -0.1, 0.1, 0.25, 0.5)],
            flush=True,
        )

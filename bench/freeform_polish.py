import sys
from unittest.mock import patch

import numpy as np
from freeform import Mesh, inputs, plot, reference, review, root, samples, verify

from viewsculpt import clay


def polish(m, vs, mirror):
    deform = clay.deform

    def aug(mesh, views, data, **kw):
        rot = np.diag([-1, 1, 1])
        extra = [
            (
                rot @ r @ rot,
                img[:, ::-1],
                mask[:, ::-1],
                lit * [-1, 1, 1, 1],
                dark * [-1, 1, 1, 1],
            )
            for r, img, mask, lit, dark in data
        ]
        kw.update(rate=0.09, steps=20, levels=(7, 4, 2.5, 1.5))
        return deform(mesh, views, data + (extra if mirror else []), **kw)

    with patch.object(clay, "deform", aug):
        q, info = clay.select(m, vs)
        return Mesh(q, m.faces), info


if __name__ == "__main__":
    tag = sys.argv[1]
    ref = reference(tag)
    vs = list(inputs(ref).values())
    refs = dict(samples(ref))
    models = {"Reference": ref, "seed": Mesh.load(root / f"clean1-{tag}.glb")}
    for k in sys.argv[2:]:
        m = Mesh.load(root / f"{k if k != 'plain' else 'rescue'}-{tag}.glb")
        obj, info = polish(m, vs, k == "mirror" or k == "rescue")
        print(
            k,
            info["selected"],
            clay.measure(obj, vs),
            review(obj, refs),
            verify(obj, None),
            flush=True,
        )
        obj.save(root / f"p-{k}-{tag}.glb")
        models[k] = obj
        plot(f"freeform/p-{tag}.png", models, ["front", 37, 125, -45], True)

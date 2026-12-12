"""Try an inverse-filter detector, then optimize against the original images only."""

from dataclasses import replace

import numpy as np
from edge49_review import save
from fillet53_inverse import undo
from fillet53_run import dst, images, truth
from transfer_review import names, samples

from viewsculpt import Mesh, prepare
from viewsculpt.fillet import adjust, detect, errors, measure
from viewsculpt.metrics import score

rows = []
for t in ["plate", "bin"]:
    m = Mesh.load(dst / f"{t}-before.glb")
    vs = prepare(images(t), 192, aligned=True)
    ref = dict(samples(truth(t)))
    old = measure(m, vs)
    for k in ["blur", "offset"]:
        change = [replace(v, rgb=undo(v.rgb, k)) for v in vs]
        v, plane, p = detect(m, change)
        assert v.name == "front"
        for scale in [1.0] if p["plain"] else [1.0, 0.75]:
            obj = adjust(m, vs, plane, p, scale)
            new = measure(obj, vs)
            miss = sum((y & ~x).sum() for x, y in zip(errors(m, vs), errors(obj, vs)))

            def stats(o):
                a = [score(ref[j], pair) for j, pair in samples(o) if j not in names]
                return np.mean([r["depth_mae"] for r in a])

            rows.append(
                dict(
                    tag=t,
                    kernel=k,
                    scale=scale,
                    depth=p["assumed_depth"],
                    old=old,
                    new=new,
                    miss=miss,
                    accepted=new < old and miss == 0,
                    before=stats(m),
                    after=stats(obj),
                )
            )
            print(rows[-1], flush=True)
            if rows[-1]["accepted"]:
                break
save(dst / "retry.csv", rows)

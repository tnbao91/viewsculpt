"""Post-audit ablation. Detect a single rib over an already flat base."""

import numpy as np
from edge49_review import save
from rib54_run import dst, images, truth
from transfer_review import names, samples

from viewsculpt import Mesh, prepare
from viewsculpt.keybed import edges, errors, measure, move, polish
from viewsculpt.metrics import score
from viewsculpt.partition import ribs


def trial(t):
    m = Mesh.load(dst / f"{t}-before.glb")
    vs = prepare(images(t), 192, aligned=True)
    v = vs[0]
    g = v.rgb.mean(2)
    z = m.render("front", 192)[0]
    box, w = next(edges(g, v.mask))
    a, b, c, d = box
    (part,) = ribs(g, [a, b + 1, c, d + 1])
    lip = np.median(96 - vs[-1].mask[::-1, a:b].argmax(0))
    plane = np.percentile(z[c + 5 : d - 4, a + 5 : b - 4], 27)
    p = dict(box=box, lip=lip, floor=plane)
    data = dict(samples(truth(t)))
    rows = []
    for factor in [0, 1.5, 2.0]:
        if factor:
            delta = min(5, w * factor - (lip - plane))
            obj = polish(m, move(m, v, p, delta, True), vs)
        else:
            obj = m
        vals = [score(data[k], pair) for k, pair in samples(obj) if k not in names]
        out = obj.render("front", 192)[0]
        rows.append(
            dict(
                tag=t,
                factor=factor,
                photo=measure(obj, vs),
                depth=np.mean([r["depth_mae"] for r in vals]),
                normal=np.mean([r["normal_deg"] for r in vals]),
                mask=sum(
                    (q & ~a).sum() for a, q in zip(errors(m, vs), errors(obj, vs))
                ),
                floor=np.median(out[c + 5 : d - 4, a + 5 : b - 4]),
                cap=out[(part[2] + part[3]) // 2, (part[0] + part[1]) // 2],
            )
        )
        print(
            t,
            factor,
            np.round(
                [
                    rows[-1][k]
                    for k in ["photo", "depth", "normal", "mask", "floor", "cap"]
                ],
                3,
            ),
            flush=True,
        )
    return rows


if __name__ == "__main__":
    save(
        dst / "planar-trial.csv",
        [row for t in ["softbar", "softlow", "bevel"] for row in trial(t)],
    )

"""Post-freeze trial for flat-bottomed single ribs. Never used by the .54 wheel."""

import numpy as np
from body_build import verify
from edge49_review import save
from rib54_atlas import fit
from rib54_run import dst, images, root, truth
from transfer_review import names, samples

from viewsculpt import Mesh, prepare
from viewsculpt.keybed import edges, errors, guard, measure, move, polish, preserve
from viewsculpt.metrics import score


def adjust(m, vs, fit, margin):
    v = vs[0]
    box, width = next(edges(v.rgb.mean(2), v.mask))
    a, b, c, d = box
    z = m.render(v.name, 192)[0]
    floor = np.percentile(z[c + 5 : d - 4, a + 5 : b - 4], 27)
    lip = np.median(96 - vs[-1].mask[::-1, a:b].argmax(0))
    x0, x1, y0, y1 = fit["part"]
    height = np.percentile(z[y0:y1, x0:x1], 95) - floor
    span = fit["high"] - fit["low"]
    estimated = fit["low"] + 0.4 * min(1, span)
    clearance = width * (0.35 if span < 1 else margin)
    delta = np.clip(estimated + clearance - (lip - floor), 0, 9)
    obj = move(m, v, dict(box=box, floor=floor), delta, True)
    q = m.vertices * 96
    x, y, h = q.T
    x = x + 95.5
    y = 95.5 - y
    edge = np.maximum.reduce([x0 - x, x - x1 + 1, y0 - y, y - y1 + 1])
    u = np.clip((h - floor - 0.35) / (height - 0.7), 0, 1)
    cap = np.clip((4 - edge) / 3, 0, 1) * u * u * (3 - 2 * u)
    raw = obj.vertices.copy()
    raw[:, 2] += cap * (estimated - height) / 96
    raw = preserve(obj.vertices, raw, m.faces, cap > 0)
    raw, _ = guard(obj.vertices, raw, m.faces)
    return polish(m, Mesh(raw, m.faces), vs, 64)


def run(t):
    vs = prepare(images(t), 192, aligned=True)
    m = Mesh.load(dst / f"{t}-before.glb")
    data = dict(samples(truth(t)))
    info = fit(t)
    rows = []
    for margin in [0, 1.0, 1.4]:
        if info["high"] == info["low"] and margin > 1:
            continue
        obj = adjust(m, vs, info, margin) if margin else m
        verify(obj, 2)
        vals = [score(data[k], pair) for k, pair in samples(obj) if k not in names]
        z = obj.render("front", 192)[0]
        rows.append(
            dict(
                tag=t,
                margin=margin,
                depth=np.mean([r["depth_mae"] for r in vals]),
                normal=np.mean([r["normal_deg"] for r in vals]),
                photo=measure(obj, vs),
                mask=sum(
                    (y & ~x).sum() for x, y in zip(errors(m, vs), errors(obj, vs))
                ),
                floor=z[97, 73],
                cap=z[97, 104],
            )
        )
        print(
            t,
            margin,
            np.round(
                [
                    rows[-1][k]
                    for k in ["depth", "normal", "photo", "mask", "floor", "cap"]
                ],
                3,
            ),
            flush=True,
        )
        if margin:
            obj.save(root / f"{t}-trial-{margin}.glb")
    return rows


if __name__ == "__main__":
    save(
        dst / "joint-trial.csv",
        [r for t in ["softbar", "softlow", "bevel"] for r in run(t)],
    )

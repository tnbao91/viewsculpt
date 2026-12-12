"""Frozen post-.54 fit against two GT depths per input."""

import time

import numpy as np
from body_build import verify
from depth55 import cases, images, names, root
from edge49_review import save
from rib54_joint import adjust
from transfer_review import samples

from viewsculpt import Mesh, prepare
from viewsculpt.cap_profile import solve
from viewsculpt.keybed import edges, errors, measure
from viewsculpt.metrics import score
from viewsculpt.partition import ribs
from viewsculpt.sweep import illumination


def fit(vs, m):
    v = vs[0]
    g = v.rgb.mean(2)
    box, w = next(edges(g, v.mask))
    a, b, c, d = box
    (part,) = ribs(g, [a, b + 1, c, d + 1])
    lights = illumination(m, vs)[2]
    params, cost, _ = solve(g, part, lights)
    span = params[cost < cost.min() + 0.3, 1]
    return dict(part=part, width=w, low=span.min(), high=span.max(), cost=cost.min())


def audit(t):
    path = root / t
    m = Mesh.load(path / "base.glb")
    vs = prepare(images(t), 192, aligned=True)
    try:
        data = fit(vs, m)
        print(t, data, flush=True)
        obj = adjust(m, vs, data, 1.4)
        obj.save(path / "trial.glb")
        obj = Mesh.load(path / "trial.glb")
        verify(obj)
        if any((y & ~x).any() for x, y in zip(errors(m, vs), errors(obj, vs))):
            raise ValueError("mask")
        status = "adjusted"
    except (ValueError, StopIteration) as e:
        status = type(e).__name__ + " " + str(e)
        obj = m
    print(t, status, flush=True)
    rows = []
    for stage, mesh in [("base", m), ("tested", obj)]:
        z = mesh.render("front", 192)[0]
        pred = 21 - np.median(z[68:120, 58:71])
        vals = dict(samples(mesh))
        photo = measure(mesh, vs)
        for gap in (2, 10):
            ref = Mesh.load(path / f"gap{gap}.glb")
            metrics = [score(p, vals[k]) for k, p in samples(ref) if k not in names]
            row = dict(
                tag=t,
                stage=stage,
                status=status,
                gap=gap,
                true=gap + cases[t][0],
                pred=pred,
                photo=photo,
                depth=np.mean([r["depth_mae"] for r in metrics]),
                normal=np.mean([r["normal_deg"] for r in metrics]),
            )
            print(
                t,
                stage,
                gap,
                np.round([pred, photo, row["depth"], row["normal"]], 3),
                flush=True,
            )
            rows.append(row)
    save(path / "results.csv", rows)
    return rows


if __name__ == "__main__":
    pending = list(cases)
    rows = []
    end = time.monotonic() + 900
    while pending:
        for t in pending[:]:
            if (root / t / "base.json").exists():
                rows += audit(t)
                pending.remove(t)
        if time.monotonic() > end:
            raise TimeoutError(pending)
        time.sleep(1)
    save(root / "results.csv", rows)

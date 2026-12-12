"""Diagnose single raised bars ignored by the non-planar floor branch."""

from edge49_review import save
from rib54_run import dst, images

from viewsculpt import Mesh, prepare
from viewsculpt.cap_profile import solve
from viewsculpt.keybed import edges
from viewsculpt.partition import ribs
from viewsculpt.sweep import illumination


def fit(t):
    vs = prepare(images(t), 192, aligned=True)
    v = vs[0]
    g = v.rgb.mean(2)
    box, w = next(edges(g, v.mask))
    a, b, c, d = box
    (part,) = ribs(g, [a, b + 1, c, d + 1])
    mesh = Mesh.load(dst / f"{t}-before.glb")
    lights = illumination(mesh, vs)[2]
    params, cost, obs = solve(g, part, lights)
    span = params[cost < cost.min() + 0.3, 1]
    return dict(
        tag=t,
        part=part,
        width=w,
        best=params[cost.argmin(), 1],
        cost=float(cost.min()),
        low=span.min(),
        high=span.max(),
    )


if __name__ == "__main__":
    rows = []
    for t in ["softbar", "softlow", "bevel"]:
        row = fit(t)
        rows.append(row)
        print(row, flush=True)
    save(dst / "atlas.csv", rows)

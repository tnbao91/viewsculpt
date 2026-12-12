import numpy as np
from body_caps import estimates, fit_pair
from body_eval import report
from body_guard import accept, check
from body_mirror import detect, ramp
from body_probe import OUT, dest, inputs, names
from inverse import optimize
from lod_repair import fix, validate
from scipy.sparse import coo_matrix

from viewsculpt import Mesh, prepare


def protect(m, big, geo, info, amount=1, steps=12):
    v = m.vertices * 96
    weights = ramp((-v[:, 1] + 2) / 5)
    for c, Q in geo:
        d = v - c
        dist = np.sqrt(((d @ np.linalg.inv(Q)) * d).sum(1))
        weights *= 1 - amount * ramp((1.14 - dist) * 8)
    refined = optimize(
        m, big, steps=36, rate=0.18, tether=0.18, pooled=True, mobility=weights
    )
    v = refined.vertices * 96
    f = m.faces
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    deg = A.sum(1).A1[:, None]
    distal = ramp(((info["cut"] - v[:, 2] - 95.5) * info["zsign"] + 18) / 15) * ramp(
        (v[:, 0] + 95.5 - info["axis"]) * info["sign"] / 20
    )
    w = (weights * (0.22 + 0.78 * distal))[:, None]
    for _ in range(steps):
        for a in [0.53, -0.31]:
            v += a * w * ((A @ v) / deg - v)
    return fix(Mesh(v / 96, f))[0]


def run():
    src, views = inputs()
    info = detect(views)
    ref = check(src, views, info)
    _, geo, _ = fit_pair(src, views, next(estimates(src, views)))
    big = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 384, aligned=True)
    m = Mesh.load(dest / "small.glb")
    models = {"Prior": src, "smooth": Mesh.load(dest / "smooth.glb")}
    for name, amount, steps in [
        ("locked", 1.0, 12),
        ("blend", 0.78, 24),
        ("relax", 1.0, 42),
    ]:
        out = protect(m, big, geo, info, amount, steps)
        p = dest / (name + ".glb")
        out.save(p)
        out = Mesh.load(p)
        validate(out, 2)
        print(name, accept(ref, check(out, views, info)), flush=True)
        models[name] = out
    report(models, "lock")


if __name__ == "__main__":
    run()

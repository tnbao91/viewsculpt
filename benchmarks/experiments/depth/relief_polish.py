"""Optimize locally visible layers against the original camera pixels."""

import numpy as np
from part_fit import draw, project, shape
from scipy.optimize import minimize
from scipy.special import expit


def geom(p):
    return (p[:3], np.diag(p[3:] ** 2)) if len(p) == 6 else shape(p[:7], p[7], 192)


def optimize(target, others, views, light):
    y, x = np.indices((192, 192))
    samples = []
    for v in views:
        (a, b, c), S = project(*geom(target), v.R, 192)
        sel = (abs(x - a) < np.sqrt(S[0, 0]) + 3) & (abs(y - b) < np.sqrt(S[1, 1]) + 3)
        u, w = x[sel], y[sel]
        z = np.full_like(u, -200.0, dtype=float)
        baseline = np.zeros_like(z)
        gray = v.rgb.mean(2)[sel]
        L = light[v.name]
        for p in others:
            t, d, g = draw(u, w, *project(*geom(p), v.R, 192), L)
            ahead = (t > 0) & (d > z)
            baseline[ahead] = g[ahead]
            z[ahead] = d[ahead]
        inside = v.mask[sel]

        def penalty(g, gray=gray):
            return 1 - 1 / (1 + ((gray - g) / 9) ** 2)

        error = np.where(z > -180, penalty(baseline), 0.9)
        samples.append((u, w, z, error, L, gray, inside, v.R))

    def objective(q):
        total = 2 * np.sum((q - target) ** 2)
        for u, w, z, base, L, gray, inside, R in samples:
            t, d, g = draw(u, w, *project(*geom(q), R, 192), L)
            diff = 1 - 1 / (1 + ((gray - g) / 9) ** 2)
            weight = expit(100 * (t - 0.006)) * expit(6 * (d - z))
            total += np.sum(weight * np.where(inside, diff - base, 1.5))
        return total

    radius = np.minimum(
        0.28 * np.maximum(1, abs(target)), 1.7 if len(target) == 6 else 0.65
    )
    result = minimize(
        objective,
        target,
        method="Powell",
        bounds=list(zip(target - radius, target + radius)),
        options={"maxiter": 7, "xtol": 0.008},
    )
    return result.x if result.fun < objective(target) else target


def polish(views, light, head, parts, supports):
    objects = [*supports, *parts]
    for i, p in enumerate(objects):
        objects[i] = optimize(p, [head, *objects[:i], *objects[i + 1 :]], views, light)
    return objects[len(supports) :], objects[: len(supports)]


if __name__ == "__main__":
    import json
    import sys

    from body_build import verify
    from edge_select import loss
    from relief_build import diagnose
    from relief_patch import compose
    from relief_probe import dest, inputs

    from viewsculpt import Mesh

    for spec in sys.argv[1:]:
        mode, tag = spec.split("/")
        m, v, lighting = inputs(tag, mode, "candidate")
        src = dest / "combined" / spec
        data = json.loads((src / "decision.json").read_text())["attempts"][0]
        h = np.array(data["shell"])
        ps, ss = polish(
            v,
            lighting,
            h,
            list(np.array(data["parts"])),
            list(np.array(data["supports"])),
        )
        print(spec, np.round(ps, 2), np.round(ss, 2), flush=True)
        try:
            mesh = compose(m, h, ps, ss, margin=0.8, reach=0.6)
            mesh.save(src / "polish.glb")
            out = Mesh.load(src / "polish.glb")
            verify(out, None)
            gain = loss(m, v, lighting) - loss(out, v, lighting)
            print(
                "gain",
                gain.round(1),
                gain.sum(),
                diagnose(out, v, lighting, h),
                flush=True,
            )
        except ValueError as e:
            print(str(e)[:150])

"""Coherent normal offsets on the periodic surface."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from tube_trial import basis

from viewsculpt.clay_math import distance, grad, pooled_light
from viewsculpt.mesh import Mesh, normals
from viewsculpt.surface import guard


def polish(obj, views, h=6, width=2):
    n = len(views[0].mask)
    data = []
    samples = []
    for view in views:
        z, p = obj.render(view.name, n)
        mask = nd.binary_erosion(view.mask)
        img = view.rgb.mean(2)
        use = mask & np.isfinite(z)
        if use.sum() < 24 or img[use].std() < 2:
            raise ValueError("No visible shading")
        samples.append((p[use], img[use]))
        data.append((view.R, img, mask))
    light = pooled_light(samples)
    data = [(*x, *light) for x in data]
    v = obj.vertices * (n / 2)
    f = obj.faces
    directions = normals(v, f)
    fields = [distance(s.mask) for s in views]
    A = basis(np.arange(256) * 2 * np.pi / 256, h)
    B = basis(np.arange(64) * 2 * np.pi / 64, width)
    shape = (A.shape[1], B.shape[1])

    def motion(x):
        return (A @ x.reshape(shape) @ B.T).ravel()

    def objective(x):
        step = motion(x)
        loss, g, _ = grad(
            v + step[:, None] * directions, f, data, clip=5, contours=(600, fields)
        )
        gx = (g * directions).sum(1) + 5 * step
        return loss + 2.5 * (step @ step), (A.T @ gx.reshape(256, 64) @ B).ravel()

    res = minimize(
        objective,
        np.zeros(np.prod(shape)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=35, maxls=8, maxfun=55),
    )
    step = motion(res.x)
    if abs(step).max() > n / 40:
        raise ValueError("Excessive offset")
    p, stats = guard(obj.vertices, (v + directions * step[:, None]) * 2 / n, f)
    return Mesh(p, f)


if __name__ == "__main__":
    from tube_cases import pics, plot, ref, review, samples
    from tube_trial import tube

    from viewsculpt import prepare
    from viewsculpt.clay import measure

    for tag in ["curl", "oval", "tilt", "edge", "wide"]:
        obj = ref(tag)
        vs = prepare(pics(obj), 192, aligned=True)
        refs = dict(samples(obj))
        m, _ = tube(vs, 2)

        def check(m):
            print(tag, round(measure(m, vs)), review(m, refs).round(5), flush=True)

        check(m)
        models = {"Reference": obj, "Fit": m}
        for i in range(3):
            m = polish(m, vs)
            models[f"Round {i + 1}"] = m
            check(m)
        plot(f"tubes/light-{tag}.png", models, ["front", "left", "top", 37, -45], True)
